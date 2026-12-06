# Seed 0: every run still needed before RC-C1 and RC-EX1 can run completely (2026-12-06)

Follows `SESSIONS_2026-11-24_seed0_phase_b.md` (its cell, section 2, is the one the card runs
below use). **Every hour here is an estimate**, from the measured passes named in each row. The
weekly quota is about 30 T4 hours per account and a session stops at 12 h; every row here is
under 6 h. A T4 x2 session counts once against the quota.

## 1. What each final step still lacks

**RC-C1** (Soheil, CPU; stops before computing anything if any of its 28 arms lacks seed-0 test
outcomes, card section 2a): E10's hand-off (X1b), E8 at B1 and B3, E4. Everything else is
saved: E10Q is `e10q-seed0` (Z1, Amir; holds `E10Q_seed0_quantized` and `E10Q_seed0_outcomes`,
shared with Soheil and account 3 by the run), A1 is `a1-b2-seed0`, the B1 / B3 grid and E8 B2
are saved.

**RC-EX1** (CPU; reads whatever is attached and lists what is missing):

- validation outcomes not in any known dataset (the old notebook outputs are not searched, as the
  research lead decided for FBR on 2026-12-03): E5 magnitude, E5 activation and E7 at B2 (FBR
  cell (v-a)); E5 Taylor, E6 and E7U at B2, E5R at B2 unless its resume's file is in
  `e5r-b2-test-outcomes`; E1 and E2; E10. E0's is in `r1-e0-test-outcomes`; E3, E9, E10Q, E8 B2,
  the B1 / B3 grid and the A-series saved theirs;
- the mask audit's margins of the runs evaluated before 2026-11-20: E3 `w4`, `w8`, `w8a8` and
  E9, all three splits (audit-only reruns). The B2 arms' new validation passes save theirs;
- decoded probe answers on the test splits (section 3e): only for arms whose model was saved,
  table below;
- the phase-B arms still to run: E8 B1 and B3, P7 (A5 `logprob_drop`), P10 (A6
  `heads_channels`), E4.

**Decoded test answers: which models exist.** `fbr_probe_answers.py` loads the run's model as
stage 06 does, so it needs the saved model (a pruned arm also replays the committed
`removal.json` on the saved pruned weights).

| Model saved (section 3e can run) | Model not saved (section 3e cannot run without repeating the run) |
|---|---|
| E0 (`e0-teacher-adapter`), E1 (`e1-seed0-adapter`), E2 (`e2-seed0-adapter`), E10 (`e10-seed0-adapter`) | E5 x 3 and E6 at B1 and B3 (their sessions export outcomes only) |
| E3 `w4`, `w8`, `w8a8` (`e3-seed0-handoff`), E3 `awq_w4` (`e3-seed0-awq`), E9 (`e9-seed0-quantized`) | A1-A6 (outcomes only; the cards write no model hand-off) |
| E5 x 3, E6, E7, E5R, E7U at B2 (`g2-b2-seed0-pruned-s1`, `-s1b`, `-s2`, `-s2b`, `-s4`, `-s5`, `-s5b`) | E8 at B1 and B3 (RC-E8 exports the quantized model of B2 only) |
| E7 at B1 and B3 (`e7-b1-seed0`, `e7-b3-seed0`), E8 at B2 (`e8-b2-seed0`), E10Q (`e10q-seed0`), E4 (its last session's dataset) | |

RC-EX1 section 3e's list of 18 runs included E5 activation at B1; its model was not saved.

**Waiting for the research lead: decoding in the same session.** E8 B1 / B3, P7 and P10 keep no
model, but the card leaves it on disk at the end of the session (only an exported model is
moved into `handoff/`; `card_runner.export_handoffs`). Their test answers can be decoded there,
about 0.7 h more each, by these lines after the `run_card.py` line of the session cell (shown for
E8 B1; P7 `--exp A5 --variant logprob_drop --budget B2`, P10 `--exp A6 --variant heads_channels
--budget B2`, E8 B3 `--budget B3`):

```bash
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
for SPLIT in test test_unfiltered; do
  CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf python scripts/fbr_probe_answers.py --exp E8 --budget B1 \
    --seed 0 --data-root "$DATA" $FROM --any-split -o evaluation.split=$SPLIT 2>&1 | tail -3 | sed -E 's/, [0-9]+ parse failures//'
done
python scripts/save_dataset.py --name ex1-passes-e8-b1 --src /kaggle/working/outputs/fbr
```

Once these sessions run without it, the option is lost for them (a rerun would repeat the whole
compression). E4 is not affected: its last session exports its model (row PS3).

## 2. The runs, by account

Inputs: **D** = `medcompress-data`, **A** = `e2-seed0-adapter`, **C** = `e0-teacher-cache`.
Card runs use the session cell of the 2026-11-24 page (section 2) with the row's `ARGS` and
`SLUG`; the passes (RC-EX1 sections 3b and 3e) use the cell of section 3 below with the row's
lines. Every cell saves its dataset itself (`--save-dataset` or `save_dataset.py`; Kaggle
Secrets attached); if the report or log shows a save error, save the folder by hand.

| # | Account | What | Inputs | Estimate | Save as |
|---|---|---|---|---|---|
| X1b | Soheil (CPU) | E10's test outcomes checked and re-packed (2026-11-24 page, X1b cell) | `e10-test-outcomes` only | minutes | `e10-seed0-outcomes` |
| T2, T3, T4 | Soheil, one after another | `--card RC-E4 --seed 0` with `MEDCOMPRESS_STOP_AFTER_HOURS=3.8` (2026-11-24 page, "E4, session T2 onwards"); T3 / T4 only if the previous report says PAUSED | D, C and only the previous session's `e4-seed0-s<n-1>` | about 4.2 h each, at most 12.6 h | `e4-seed0-s<n>` |
| E8-B1 | Soheil (or Amir, see below) | `--card RC-E8 --seed 0 --budget B1` | D, A, `e7-b1-seed0` | about 3.5 h (Q1, E8 at B2, took about 3.5 h) | `e8-b1-seed0` |
| E8-B3 | Soheil (or Amir) | `--card RC-E8 --seed 0 --budget B3` | D, A, `e7-b3-seed0` | about 3.5 h | `e8-b3-seed0` |
| PS1 | Soheil | passes: validation E1, E2; decoded tests E1, E2, E7 B1, E7 B3 | D, A, `e1-seed0-adapter`, `e7-b1-seed0`, `e7-b3-seed0` | about 4.0 h (validation about 0.6 h per arm; decoding about 0.25 h filtered + 0.4 h unfiltered per model) | `ex1-passes-soheil-a` |
| PS2 | Soheil (run first: the first decoding of a test split on Kaggle) | passes: validation E10; decoded tests E10 | D, `e10-seed0-adapter` only (a 2B row: never attach a 3B arm's hand-off with it) | about 1.1 h | `ex1-passes-soheil-e10` |
| PS3 | Soheil (after E4's last session) | passes: decoded tests E4 | D, A, the last `e4-seed0-s<n>` | about 0.8 h | `ex1-passes-soheil-e4` |
| PA1 | Amir, **T4 x2** | passes: E9 audit-only (val, test, unfiltered); decoded tests E0, E9 (both on two T4s) | D, `e0-teacher-adapter`, `e9-seed0-quantized`; RC-E9's outputs dataset if Amir still has it (its name is not recorded; with it the audit flips are checked against the saved ones) | about 3.6 h (E9's validation pass took 56 min in full; the teacher's decoding about twice a student's, an estimate) | `ex1-passes-amir-teacher` |
| PA2 | Amir | passes: decoded tests E7 B2, E8 B2 | D, A, `g2-b2-seed0-pruned-s4`, `e8-b2-seed0` | about 1.5 h | `ex1-passes-amir-e8` |
| PA3 | Amir | passes: decoded tests E10Q (a 2B row) | D, `e10-seed0-adapter`, `e10q-seed0` | about 0.8 h | `ex1-passes-amir-e10q` |
| V-A | account 3 (the FBR card; STATUS said Soheil, with no recorded reason: either account that reads the three pruned datasets) | FBR cell (v-a): validation E5 magnitude, E5 activation, E7 at B2 (RC-FBR card) | D, A, `g2-b2-seed0-pruned-s1`, `-s1b`, `-s4` | about 2 h | `fbr-registered-val-outcomes` |
| PC1 | account 3 | passes: validation E5 Taylor, E6, E7U, E5R (skipped if its file is attached); decoded tests E5R, E7U | D, A, `g2-b2-seed0-pruned-s2`, `-s2b`, `-s5`, `-s5b`, `e5r-b2-test-outcomes` | about 3.8 h | `ex1-passes-acc3-b2a` |
| PC2 | account 3 | passes: decoded tests E5 magnitude, activation, Taylor, E6 at B2 | D, A, `g2-b2-seed0-pruned-s1`, `-s1b`, `-s2`, `-s2b` | about 2.8 h | `ex1-passes-acc3-b2b` |
| PC3 | account 3 | passes: E3 `w4`, `w8`, `w8a8` audit-only (val, test, unfiltered); decoded tests E3 x 4 | D, A, `e3-seed0-handoff`, `e3-seed0-awq` | about 5.5 h (9 audit passes about 10 min each; `awq_w4` decodes about 3x slower, its kernel) | `ex1-passes-acc3-e3` |
| P7 | account 3 | `--card RC-A5 --seed 0 --variant logprob_drop` | D, A, C | 4.0 h | `a5-logprob-b2-seed0` |
| P10 | account 3 | `--card RC-A6 --seed 0 --variant heads_channels` | D, A, C | 5.1 h | `a6-heads-b2-seed0` |
| 3g | account 3 (CPU) | RC-EX1 cell (3g): the native readout on validation | D, `fbr-probe-answers-acc3` | 10-15 min | nothing; send the zip |
| V-B | account 3 (CPU) | FBR cell (v-b), the gate, after V-A | the four `fbr-pilot-*`, `fbr-probe-answers-acc3`, `fbr-registered-val-outcomes` | 20-30 min | nothing; send the zip |
| C1 | Soheil (CPU), last | RC-C1 (its card) | D and the 28 datasets of its section 2a | CPU | nothing; send the zip |
| EX1 | any account that reads every dataset (CPU), last | RC-EX1 cell (3d), the full pass | its section 3d list plus every `ex1-passes-*`, `fbr-registered-val-outcomes`, `e10-seed0-outcomes`, `e10q-seed0`, `e8-b1-seed0`, `e8-b2-seed0`, `e8-b3-seed0`, the B1 / B3 grid datasets, the A-series datasets, the last `e4-seed0-s<n>` | 15-30 min | nothing; send the zip |

**Hours per account (GPU, estimates).** Soheil: E4 up to 12.6, E8 7.0, passes 5.9 = about 25.5
h. Amir: about 5.9 h. Account 3: about 23.2 h. If Soheil shares `e7-b1-seed0` and `e7-b3-seed0`
with Amir (read), Amir runs E8-B1 and E8-B3 (he owns the RC-E8 card): Soheil about 18.5 h, Amir
about 12.9 h. Their reports (G9, G10 of 2026-11-25) predate `--save-dataset` and have no "Saved
as a dataset" line, so whether they are shared is not recorded; Soheil checks the datasets'
Sharing tab.

**The E7 B1 / B3 hand-offs hold the pruned models:** G9's report lists `E7_seed0_B1_pruned`
(6.89 GB) and `E7_seed0_B1_outcomes`, G10's `E7_seed0_B3_pruned` (5.12 GB) and
`E7_seed0_B3_outcomes`, as RC-E8 at B2 read `E7` from `g2-b2-seed0-pruned-s4`. RC-E8 needs the
E2 adapter and the E7 pruned model of the same budget (`cards.py`), nothing else.

**What C1 reads from other accounts** (shared with Soheil, read): `e3-seed0-handoff`,
`e3-seed0-awq`, account 3's `E5_seed0_outcomes` (Taylor) and `E6_seed0_outcomes`, Amir's E7 B2
test outcomes, `e5-mag-b1-seed0`, `e5-mag-b3-seed0`, `e5-act-b1-seed0`, `e5-act-b3-seed0`,
`e5-tay-b1-seed0`, `e5-tay-b3-seed0`, `e6-b1-seed0`, `e6-b3-seed0`, `e8-b2-seed0`,
`a1-b2-seed0`, `e10q-seed0` (shared by the run), and `e8-b1-seed0` / `e8-b3-seed0` if Amir runs
them. The names of the B2 test-outcome datasets of E5, E6 and E7 are not recorded here.

**Datasets whose names are not recorded here; their owners confirm they still exist.**
- The B2 test outcomes of E5 magnitude and activation (Soheil), E5 Taylor and E6 (account 3) and
  E7 (Amir): RC-C1 stops without them. If one is gone: the arm's two test passes again from its
  pruned dataset (`06_evaluate.py ... -o evaluation.split=test` and `test_unfiltered`, as in
  cell X1 with that arm's `--exp`), about 1.4 h per arm (32 + 50 min measured).
- RC-E9's outputs dataset (Amir; E9's outcomes of all three splits, read by RC-EX1): if it is
  gone, PA1's three E9 lines drop `--audit-only` (the full passes then write the outcomes and
  the audit margins), about 3 h more (E9's validation pass took 56 min).

**Not in this plan:** the FBR follow-up (only if the gate passes and the research lead confirms;
no code before); PolypGen (RC-X2, blocked on the download).

## 3. The passes cell (RC-EX1 sections 3b and 3e)

Kaggle: GPU T4 (T4 x2 for PA1), Internet on, Kaggle Secrets attached. Attach the row's inputs,
then put the row's lines (below) in place of the marked block. Each pass runs in its own process;
the first that fails stops the loop (so a problem costs one pass, not the session). Validation
passes print "largest difference" against the committed rows (expected about 0); audit-only
passes print "audit flips equal the saved ones" when the saved outcomes are attached; decoding
prints "wrote ... probes". The summary at the end shows no metric and no count from a test split
(the parse-failure counts are cut from it); the full log stays on Kaggle.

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
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ---- the row's lines: SLUG, JOBS ("<GPUs>|<script and its arguments>"), any extra line ----
SLUG=ex1-passes-soheil-e10
JOBS=(
  "0|save_outcomes.py --exp E10 -o evaluation.split=val"
  "0|fbr_probe_answers.py --exp E10 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E10 --any-split -o evaluation.split=test_unfiltered"
)
# ---- end of the row's lines ----
LOG=/kaggle/working/passes.txt
for JOB in "${JOBS[@]}"; do
  [ -n "$JOB" ] || continue
  GPUS=${JOB%%|*}; CMD=${JOB#*|}
  echo "== $CMD (GPUs $GPUS)" | tee -a $LOG
  CUDA_VISIBLE_DEVICES=$GPUS python scripts/$CMD --seed 0 --data-root "$DATA" $FROM 2>&1 | tee -a $LOG
  CODE=${PIPESTATUS[0]}; echo "exit code: $CODE" | tee -a $LOG
  [ "$CODE" = 0 ] || { echo "STOP: this pass failed; the passes after it did not run" | tee -a $LOG; break; }
done
grep -E "^==|wrote|largest difference|audit flips|exit code|STOP|Error" $LOG \
  | sed -E 's/, [0-9]+ parse failures//'                          # no test-split count in the summary
mkdir -p /kaggle/working/passes                                  # only the files the passes wrote
for SUB in rescored fbr; do
  [ -d "$MEDCOMPRESS_OUTPUT_ROOT/$SUB" ] && cp -r "$MEDCOMPRESS_OUTPUT_ROOT/$SUB" /kaggle/working/passes/
done
find /kaggle/working/passes -type f | sort                        # names only
python scripts/save_dataset.py --name "$SLUG" --src /kaggle/working/passes \
  2>&1 | tee -a $LOG                                               # never stops the cell
```

Send the summary the cell prints (from the first `==` line to the `DATASET` line), not
`passes.txt`. Nothing to commit (the files stay in the dataset; the CPU passes read them).

**The rows' lines.** The cell above carries PS2's. For the others, replace the block with:

PS1 (Soheil):

```bash
SLUG=ex1-passes-soheil-a
JOBS=(
  "0|save_outcomes.py --exp E1 -o evaluation.split=val"
  "0|save_outcomes.py --exp E2 -o evaluation.split=val"
  "0|fbr_probe_answers.py --exp E1 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E1 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E7 --budget B1 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E7 --budget B1 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E7 --budget B3 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E7 --budget B3 --any-split -o evaluation.split=test_unfiltered"
)
```

PS3 (Soheil, after E4's last session):

```bash
SLUG=ex1-passes-soheil-e4
JOBS=(
  "0|fbr_probe_answers.py --exp E4 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E4 --any-split -o evaluation.split=test_unfiltered"
)
```

PA1 (Amir, T4 x2; the first line copies RC-E9's saved outcomes into the output root when that
dataset is attached, so the audit flips are compared):

```bash
SLUG=ex1-passes-amir-teacher
F=$(find /kaggle/input -path '*/E9/nobudget/seed0/outcomes_test.npz' | head -1)
[ -n "$F" ] && mkdir -p "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget" && cp -r "$(dirname "$F")" "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget/seed0"
JOBS=(
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=val --audit-only"
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=test --audit-only"
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=test_unfiltered --audit-only"
  "0,1|fbr_probe_answers.py --exp E0 --any-split -o evaluation.split=test"
  "0,1|fbr_probe_answers.py --exp E0 --any-split -o evaluation.split=test_unfiltered"
  "0,1|fbr_probe_answers.py --exp E9 --any-split -o evaluation.split=test"
  "0,1|fbr_probe_answers.py --exp E9 --any-split -o evaluation.split=test_unfiltered"
)
```

PA2 (Amir):

```bash
SLUG=ex1-passes-amir-e8
JOBS=(
  "0|fbr_probe_answers.py --exp E7 --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E7 --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E8 --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E8 --budget B2 --any-split -o evaluation.split=test_unfiltered"
)
```

PA3 (Amir):

```bash
SLUG=ex1-passes-amir-e10q
JOBS=(
  "0|fbr_probe_answers.py --exp E10Q --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E10Q --any-split -o evaluation.split=test_unfiltered"
)
```

PC1 (account 3; the extra line drops E5R's validation pass when its resume's file is attached,
since two different copies of one file stop the analysis):

```bash
SLUG=ex1-passes-acc3-b2a
JOBS=(
  "0|save_outcomes.py --exp E5 --variant taylor --budget B2 -o evaluation.split=val"
  "0|save_outcomes.py --exp E6 --budget B2 -o evaluation.split=val"
  "0|save_outcomes.py --exp E7U --budget B2 -o evaluation.split=val"
  "0|save_outcomes.py --exp E5R --budget B2 -o evaluation.split=val"
  "0|fbr_probe_answers.py --exp E5R --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E5R --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E7U --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E7U --budget B2 --any-split -o evaluation.split=test_unfiltered"
)
find /kaggle/input -path '*/E5R/B2/seed0/outcomes.npz' | grep -q . && echo "E5R's validation outcomes are attached: its pass is skipped" && JOBS=("${JOBS[@]/*E5R*split=val*/}")
```

PC2 (account 3):

```bash
SLUG=ex1-passes-acc3-b2b
JOBS=(
  "0|fbr_probe_answers.py --exp E5 --variant magnitude --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E5 --variant magnitude --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E5 --variant activation --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E5 --variant activation --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E5 --variant taylor --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E5 --variant taylor --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E6 --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E6 --budget B2 --any-split -o evaluation.split=test_unfiltered"
)
```

PC3 (account 3):

```bash
SLUG=ex1-passes-acc3-e3
JOBS=()
for V in w4 w8 w8a8; do
  for SPLIT in val test test_unfiltered; do
    JOBS+=("0|save_outcomes.py --exp E3 --variant $V -o evaluation.split=$SPLIT --audit-only")
  done
done
for V in w4 w8 w8a8 awq_w4; do
  for SPLIT in test test_unfiltered; do
    JOBS+=("0|fbr_probe_answers.py --exp E3 --variant $V --any-split -o evaluation.split=$SPLIT")
  done
done
```

## 4. Order

1. Now: X1b (Soheil, CPU); PS2 (Soheil, about 1.1 h: the first decoding of a test split on
   Kaggle; the other decoding rows wait for its summary); T2 (Soheil); V-A (account 3).
2. After PS2's summary: PS1, PA1-PA3, PC1-PC3; T3, T4 while E4 pauses; 3g and V-B (account 3,
   CPU).
   P7, P10 (account 3), E8-B1 and E8-B3 (Soheil, or Amir once the E7 datasets are shared with
   him) run once the research lead has said whether they also decode their test answers (section
   1); run before that, the option is lost for them.
3. After E4's last session: PS3.
4. Last, on CPU: C1 (RC-C1), then EX1 (RC-EX1's full pass).
