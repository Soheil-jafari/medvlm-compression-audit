# Sessions of the post hoc additions of 2026-12-27 (RC-E3 seeds 1 and 2, RC-PH1, and the analyses)

Pre-registration, section 10, amendment of 2026-12-27: parts A, B and C, **decided after the results of both tests were
seen**. Post hoc and exploratory: they change no verdict, no input of H1 to H4, no main table and no frozen number.

**PolypGen never goes to account 3.** Its images, its frozen set and every outcome on it stay with the two authors.

| Notebook | Account | Accelerator | Does | Waits for | Hours | Cell and block |
|---|---|---|---|---|---|---|
| **Q** | account 3 (`alexbd79`) | GPU T4 x2 (one is used) | B: quantize E3 `w8` and `w4` from E2 seeds 1 and 2, then validation and both internal tests | **done; rows committed 2026-12-29** | about 10.5 | section 3 |
| **P1** | Soheil | GPU T4 x2 (one is used) | A: 4 follow-up models on PolypGen | **done; rows committed 2026-12-29** | about 5.7 | section 4, block P1 |
| **P2** | Soheil | GPU T4 x2 (one is used) | A: the other 4 | **done; rows committed 2026-12-29** | about 5.7 | section 4, block P2 |
| **P3** | Soheil | GPU T4 x2 (one is used) | B: the 4 quantized models on PolypGen | **done; rows committed 2026-12-30** | about 5.8 | section 4, block P3 |
| **C1** | Soheil | none (CPU) | C: cautious or blind | **done (2026-12-27)** | about 0.3 | section 5, block C1 |
| **C2** | Soheil | none (CPU) | A's and B's analyses, and analysis D (amendment of 2026-12-30) | the research lead's answer on D's eight readings; all rows are committed (2026-12-30) | about 0.3 | section 5, block C2 |

**Splits.** Part A is two notebooks: all eight would take about 11 h, with two parts never timed on Kaggle (the
reload check and the rebuild of the pruned model), too close to the 12 h limit. The analyses are two notebooks because
together they need 68 datasets, more than the 50 a notebook may hold. Q is one notebook; a row that no longer fits
is skipped and named, and its line then runs alone in a new notebook.

**Hours: from measured times.** Quantization of seed 0 on a T4: `w8` 35.7 min, `w4` 35.4 min; its validation, filtered and
unfiltered tests: `w8` 31.2 + 31.6 + 49.7 min, `w4` 30.9 + 31.3 + 49.2 min. So 147 to 148 min per model, and 155 min are allowed
with the loads and the save. On PolypGen the registered models of part A took 63.3 to 72.6 min each, and E3 `w8` and `w4` 75.0 and
74.4 min. Added by estimate, not measured: about 10 min for the reload check and 5 min for the load per follow-up model, 8 min
per quantized model for the load and the save. The restore took 6 to 18 min. The analyses take minutes on a laptop on made-up
outcomes of PolypGen's size.

## 1. What must happen first

**Done, 2026-12-27: Soheil and Amir confirmed the exception, so Q can start.** Item 5 of the amendment of 2026-12-13 says of the seeds: "None can be
added once any external-test result exists." Part B adds four after the external results. The confirmation is recorded below the
amendment and as `confirmed` in `configs/preregistration/amendment_2026-12-27.yaml`, which the code reads: without it these four runs are
refused. P3 still waits for Q's datasets. P1, P2 and C1 depend on none of this.

## 2. Before each notebook

- **Private** notebook, Internet on, the cell of the section as the only cell with the notebook's block in place of the line
  `# ---- ROWS ----`; Save Version, then Save & Run All.
- **Secrets on** for the GPU notebooks: `KAGGLE_USERNAME` and `KAGGLE_KEY` of the notebook's own account (or its
  `KAGGLE_API_TOKEN`). The names to share with are set in the block, not by a Secret. The CPU notebooks save no dataset and need no Secret.
- **Attach by address**, exactly the datasets of the block's `session` line: a dataset's title can differ from its address.
- **The first check.** `scripts/check_session.py` tries the login, looks for every dataset by its address, compares the sharing
  names and counts the GPUs. Any problem prints a `STOP:` line for each and ends the cell before a model is loaded.
- **For Q only:** `soheiljafarifard/e2-seed1-adapter` was saved without being shared (run report of RC-E2 seed 1). It is
  now shared with `alexbd79` (Soheil, 2026-12-27). It holds a model and internal outcomes, nothing of PolypGen.
- `soheiljafarifard/medcompress-data` and account 3's own two datasets were read by account 3's earlier runs. Everything P1 to P3, C1 and C2
  read from the other accounts was attached on Soheil's account before, except Q's and P's new datasets.

## 3. Q: account 3, the quantized seeds

**Datasets (4):** `soheiljafarifard/medcompress-data`, `soheiljafarifard/e2-seed1-adapter`, `alexbd79/e2-seed2-adapter`, `alexbd79/e3-seed0-handoff`.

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
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700                                         # Kaggle's 12 h; keep 45 min spare
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
from_list() {   # the row's dataset names -> its --from arguments; empty if any of them is not attached
  local d out=""
  for d in "$@"; do
    echo "$ALL" | grep -qE "/$d/" || { echo ""; return; }
    out="$out $(echo "$ALL" | grep -E "/$d/" | sed 's/^/--from /' | tr '\n' ' ')"
  done
  echo "$out"
}
row_env() {     # own output, checkpoint and cache roots; the clone's results back to its commit
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do git checkout -q -- "$D"; git clean -fdq -- "$D"; done
}
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before the 12 h
session() {     # USER GPUS "DATASETS": every address, the login, the sharing names and the GPU, or nothing runs
  python scripts/check_session.py --user "$1" --gpus "$2" --share-with "$MEDCOMPRESS_SHARE_WITH" $3 2>&1 | tee -a "$SUMMARY"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  DATA=$(python scripts/find_inputs.py data) || exit 1
  ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
}
e3_row() {      # KEY EST(s) "INPUT DATASETS" SLUG VARIANT SEED
  local KEY=$1 EST=$2 DSETS=$3 SLUG=$4; shift 4
  time_ok "$EST" || { note "$KEY: skipped (not enough of the 12 h left)"; return; }
  row_env "$KEY"
  local FROM; FROM=$(from_list $DSETS)
  [ -n "$FROM" ] || { note "$KEY: not run (one of: $DSETS is not attached)"; return; }
  echo "== $KEY: $FROM"
  timeout -k 60 "$(stop_in)" python scripts/run_card.py --card RC-E3 --variant "$1" --seed "$2" \
    --data-root "$DATA" --out "$R" $FROM --save-dataset "$SLUG" 2>&1 | tee "$R/card.txt"
  local CODE=${PIPESTATUS[0]}
  for Z in "$R"/results_*.zip; do [ -f "$Z" ] && cp "$Z" "/kaggle/working/${KEY}_$(basename "$Z")"; done
  local D; D=$(grep -o "DATASET [A-Z]*" "$R/card.txt" | tail -1)
  note "$KEY: exit $CODE (124 = stopped before the 12 h); $SLUG: ${D:-no DATASET line}"
  grep -E "^- Outcome:|^- Saved as a dataset|^calibration set: |: wrote [0-9]+ rows, |waits for Soheil" "$R/card.txt" | sort -u | sed 's/^/    /' | tee -a "$SUMMARY"   # counts and times; no result
  [ "$D" = "DATASET OK" ] && rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"   # saved: free the disk
}
# ---- ROWS ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**The block:**

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard,stamir
session alexbd79 1 "soheiljafarifard/medcompress-data soheiljafarifard/e2-seed1-adapter alexbd79/e2-seed2-adapter alexbd79/e3-seed0-handoff"
e3_row E3-w8-s1 9300 "e2-seed1-adapter e3-seed0-handoff" e3-w8-seed1-post-hoc w8 1
e3_row E3-w8-s2 9300 "e2-seed2-adapter e3-seed0-handoff" e3-w8-seed2-post-hoc w8 2
e3_row E3-w4-s1 9300 "e2-seed1-adapter e3-seed0-handoff" e3-w4-seed1-post-hoc w4 1
e3_row E3-w4-s2 9300 "e2-seed2-adapter e3-seed0-handoff" e3-w4-seed2-post-hoc w4 2
```

**Pass lines, per model:** `calibration set: 128 images, seed 0's, in its order; settings: seed 0's (<n> fields)`; three lines
`<model> <split>: wrote <n> rows, <min> min`; `- Outcome: all steps ok`; `<model>: exit 0`; `DATASET OK`; a `SHARE OK` naming
`soheiljafarifard` and `stamir`.
**Datasets it makes:** `alexbd79/e3-w8-seed1-post-hoc`, `alexbd79/e3-w8-seed2-post-hoc`, `alexbd79/e3-w4-seed1-post-hoc`, `alexbd79/e3-w4-seed2-post-hoc`, each with the quantized model and its outcomes.
A non-finite calibration input stops that model (no image is replaced): send the lines and wait.

## 4. P1, P2, P3: Soheil's account, PolypGen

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
SET=$(dirname "$(find /kaggle/input -name external_test.csv | head -1)")
PACKED=$(find /kaggle/input -path '*polypgen-raw-packed*' -name polypgen.sqlite | head -1)
RAW=""                                                          # set by restore_release only
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700                                         # Kaggle's 12 h; keep 45 min spare
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
hide() { sed -uE "s#[^ '\"/*]+\.(jpe?g|png|tiff?|bmp)#<file>#gI; s#pg-[0-9a-f]{16}#<id>#g"; }   # no file name or id in the output
from_list() {   # the row's dataset names -> its --from arguments; empty if any of them is not attached
  local d out=""
  for d in "$@"; do
    echo "$ALL" | grep -qE "/$d/" || { echo ""; return; }
    out="$out $(echo "$ALL" | grep -E "/$d/" | sed 's/^/--from /' | tr '\n' ' ')"
  done
  echo "$out"
}
row_env() {     # own output, checkpoint and cache roots; the clone's results back to its commit
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do git checkout -q -- "$D"; git clean -fdq -- "$D"; done
}
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before the 12 h
session() {     # USER GPUS "DATASETS": every address, the login, the sharing names and the GPU, or nothing runs
  python scripts/check_session.py --user "$1" --gpus "$2" --share-with "$MEDCOMPRESS_SHARE_WITH" $3 2>&1 | tee -a "$SUMMARY"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  DATA=$(python scripts/find_inputs.py data) || exit 1
  ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
}
restore_release() {   # once, before the first model
  local TO=/kaggle/temp/polypgen-raw; mkdir -p /kaggle/temp; rm -rf "$TO"
  python scripts/polypgen.py restore --packed "$PACKED" --out "$TO" "$@" 2>&1 | hide | tee -a "$SUMMARY"
  local CODE=${PIPESTATUS[0]}
  [ "$CODE" = 0 ] || { note "restore: exit $CODE; no model was scored"; echo "===== SUMMARY ====="; cat "$SUMMARY"; exit "$CODE"; }
  RAW=$TO
}
ph_row() {      # KEY EST(s) "INPUT DATASETS" SLUG
  local KEY=$1 EST=$2 DSETS=$3 SLUG=$4; shift 4
  [ -n "$RAW" ] || { note "$KEY: not run (the release is not restored)"; return; }
  time_ok "$EST" || { note "$KEY: skipped (not enough of the 12 h left)"; return; }
  row_env "$KEY"
  local FROM; FROM=$(from_list $DSETS)
  [ -n "$FROM" ] || { note "$KEY: not run (one of: $DSETS is not attached)"; return; }
  echo "== $KEY: $FROM"
  timeout -k 60 "$(stop_in)" python scripts/run_card.py --card RC-PH1 --only "$KEY" --external-images "$RAW" --external-set "$SET" \
    --data-root "$DATA" --out "$R" $FROM --save-dataset "$SLUG" 2>&1 | hide | tee "$R/card.txt"
  local CODE=${PIPESTATUS[0]}
  for Z in "$R"/results_*.zip; do [ -f "$Z" ] && cp "$Z" "/kaggle/working/${KEY}_$(basename "$Z")"; done
  local D; D=$(grep -o "DATASET [A-Z]*" "$R/card.txt" | tail -1)
  note "$KEY: exit $CODE (124 = stopped before the 12 h); $SLUG: ${D:-no DATASET line}"
  grep -E "^- Outcome:|^- Saved as a dataset|^reload check |: wrote [0-9]+ rows, |^external_test: dropped" "$R/card.txt" | sort -u | sed 's/^/    /' | tee -a "$SUMMARY"   # counts and times; no result
  [ "$D" = "DATASET OK" ] && rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"   # saved: free the disk
}
# ---- ROWS ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Block P1** (8 datasets: `soheiljafarifard/medcompress-data`, `stamir/polypgen-raw-packed`, `stamir/polypgen-external-set`, `soheiljafarifard/e2-seed0-adapter`, `soheiljafarifard/fbrf-e2-seed0`, `alexbd79/fbrf-e5-magnitude-seed0`, `stamir/fbrf-e7-seed0`, `stamir/fbrf-e6-seed0`):

```bash
export MEDCOMPRESS_SHARE_WITH=stamir
session soheiljafarifard 1 "soheiljafarifard/medcompress-data stamir/polypgen-raw-packed stamir/polypgen-external-set soheiljafarifard/e2-seed0-adapter soheiljafarifard/fbrf-e2-seed0 alexbd79/fbrf-e5-magnitude-seed0 stamir/fbrf-e7-seed0 stamir/fbrf-e6-seed0"
restore_release
ph_row E2-recipe-s0 4920 "e2-seed0-adapter fbrf-e2-seed0" ph-e2-recipe-s0
ph_row E5-magnitude-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e5-magnitude-seed0" ph-e5-magnitude-b2-recipe-s0
ph_row E7-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e7-seed0" ph-e7-b2-recipe-s0
ph_row E6-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e6-seed0" ph-e6-b2-recipe-s0
```

**Block P2** (8 datasets: `soheiljafarifard/medcompress-data`, `stamir/polypgen-raw-packed`, `stamir/polypgen-external-set`, `soheiljafarifard/e2-seed0-adapter`, `soheiljafarifard/fbrf-e5-activation-seed0`, `stamir/fbrf-e5-taylor-seed0`, `alexbd79/fbrf-e5r-seed0`, `stamir/fbrf-e7u-seed0`):

```bash
export MEDCOMPRESS_SHARE_WITH=stamir
session soheiljafarifard 1 "soheiljafarifard/medcompress-data stamir/polypgen-raw-packed stamir/polypgen-external-set soheiljafarifard/e2-seed0-adapter soheiljafarifard/fbrf-e5-activation-seed0 stamir/fbrf-e5-taylor-seed0 alexbd79/fbrf-e5r-seed0 stamir/fbrf-e7u-seed0"
restore_release
ph_row E5-activation-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e5-activation-seed0" ph-e5-activation-b2-recipe-s0
ph_row E5-taylor-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e5-taylor-seed0" ph-e5-taylor-b2-recipe-s0
ph_row E5R-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e5r-seed0" ph-e5r-b2-recipe-s0
ph_row E7U-B2-recipe-s0 4920 "e2-seed0-adapter fbrf-e7u-seed0" ph-e7u-b2-recipe-s0
```

**Block P3** (9 datasets: `soheiljafarifard/medcompress-data`, `stamir/polypgen-raw-packed`, `stamir/polypgen-external-set`, `soheiljafarifard/e2-seed1-adapter`, `alexbd79/e3-w8-seed1-post-hoc`, `alexbd79/e2-seed2-adapter`, `alexbd79/e3-w8-seed2-post-hoc`, `alexbd79/e3-w4-seed1-post-hoc`, `alexbd79/e3-w4-seed2-post-hoc`), after Q:

```bash
export MEDCOMPRESS_SHARE_WITH=stamir
session soheiljafarifard 1 "soheiljafarifard/medcompress-data stamir/polypgen-raw-packed stamir/polypgen-external-set soheiljafarifard/e2-seed1-adapter alexbd79/e3-w8-seed1-post-hoc alexbd79/e2-seed2-adapter alexbd79/e3-w8-seed2-post-hoc alexbd79/e3-w4-seed1-post-hoc alexbd79/e3-w4-seed2-post-hoc"
restore_release
ph_row E3-w8-s1 4980 "e2-seed1-adapter e3-w8-seed1-post-hoc" ph-e3-w8-s1
ph_row E3-w8-s2 4980 "e2-seed2-adapter e3-w8-seed2-post-hoc" ph-e3-w8-s2
ph_row E3-w4-s1 4980 "e2-seed1-adapter e3-w4-seed1-post-hoc" ph-e3-w4-s1
ph_row E3-w4-s2 4980 "e2-seed2-adapter e3-w4-seed2-post-hoc" ph-e3-w4-s2
```

**Pass lines:** `RESTORE OK`; then per model `external_test: dropped 19 non-finite image(s) (19 rows) for every arm: 6323 -> 6304 images`;
for a follow-up model `reload check <model>: {'ok': True, ...`; `<model> external_test: wrote <n> rows, <min> min`; `<model>: exit 0`;
`DATASET OK`; a `SHARE OK` naming `stamir` only.
**Datasets they make:** `soheiljafarifard/ph-<model>`, one per model.
A model that does not reproduce its saved validation margins is not scored on PolypGen: send the lines and wait.

## 5. C1 and C2: Soheil's account, the analyses (CPU)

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
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
session() {     # USER "DATASETS": every address is attached, or nothing runs; no login needed (nothing is saved)
  python scripts/check_session.py --user "$1" --no-login $2 2>&1 | tee -a "$SUMMARY"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
}
analyses() {    # PARTS: first whether every part's outcomes are there, then each part; one that stops does not stop the next
  local P CODE
  for P in "$@"; do
    python scripts/post_hoc_analysis.py --part "$P" --check --outcomes /kaggle/input 2>&1 | tee -a "$SUMMARY"
    [ "${PIPESTATUS[0]}" = 0 ] || { note "STOP: $P lacks an input (above); nothing ran"; exit 1; }
  done
  for P in "$@"; do
    python scripts/post_hoc_analysis.py --part "$P" --outcomes /kaggle/input > "log_$P.txt" 2>&1; CODE=$?
    note "$P: exit $CODE"; grep -E "^$P|^\[post_hoc_analysis\]" "log_$P.txt" | sed 's/^/    /' | tee -a "$SUMMARY"   # names and counts; no value
  done
  zip -q -r "/kaggle/working/post_hoc_$(echo "$@" | tr ' ' '_').zip" results/exploratory/post_hoc paper/tables/post_hoc_*.tex
}
# ---- ROWS ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Block C1** (40 datasets), can run now:

```bash
export MEDCOMPRESS_SHARE_WITH=
session soheiljafarifard "soheiljafarifard/x2s-e1-s0 soheiljafarifard/x2s-e10-s0 soheiljafarifard/x2s-e2-s0 soheiljafarifard/x2s-e4-s0 soheiljafarifard/x2s-e5-activation-b2-s0 soheiljafarifard/x2s-e5-activation-b3-s0 soheiljafarifard/x2s-e5-magnitude-b2-s0 soheiljafarifard/x2s-e7-b1-s0 soheiljafarifard/x2s-e7-b2-s0 soheiljafarifard/x2s-e7-b3-s0 soheiljafarifard/x2s-e7u-b2-s0 stamir/x2s-e0-s0 stamir/x2s-e10q-s0 stamir/x2s-e3-awq-w4-s0 stamir/x2s-e3-w4-s0 stamir/x2s-e3-w8-s0 stamir/x2s-e3-w8a8-s0 stamir/x2s-e5-taylor-b2-s0 stamir/x2s-e5r-b2-s0 stamir/x2s-e6-b2-s0 stamir/x2s-e8-b2-s0 stamir/x2s-e9-s0 soheiljafarifard/r1-e0-test-outcomes soheiljafarifard/r1-e1-e2-test-outcomes soheiljafarifard/e5-mag-act-b2-test-outcomes soheiljafarifard/e7-b1-seed0 soheiljafarifard/e7-b3-seed0 soheiljafarifard/e10-seed0-outcomes alexbd79/e3-seed0-handoff alexbd79/e3-seed0-awq alexbd79/e4-seed0-outcomes alexbd79/e5-tay-b2-test-outcomes alexbd79/e6-b2-test-outcomes stamir/e5-act-b3-seed0 stamir/e7-b2-test-outcomes stamir/e8-b2-seed0 stamir/e10q-seed0 stamir/e5r-b2-test-outcomes stamir/e7u-b2-test-outcomes stamir/e9-seed0-outcomes"
analyses cautious
```

**Block C2** (43 datasets). The rows of Q, P1, P2 and P3 are committed (2026-12-30). The last part, `refit`, is analysis D (pre-registration section
10, amendment of 2026-12-30); `stamir/polypgen-external-set` is there for it alone, to keep `seqN` and `seqN_neg` in one half:

```bash
export MEDCOMPRESS_SHARE_WITH=
session soheiljafarifard "soheiljafarifard/x2s-e2-s0 soheiljafarifard/x2s-e2-s1 soheiljafarifard/x2s-e5-activation-b2-s0 soheiljafarifard/x2s-e5-magnitude-b2-s0 soheiljafarifard/x2s-e5-magnitude-b2-s1 soheiljafarifard/x2s-e7-b2-s0 soheiljafarifard/x2s-e7-b2-s1 soheiljafarifard/x2s-e7u-b2-s0 stamir/x2s-e2-s2 stamir/x2s-e3-w4-s0 stamir/x2s-e3-w8-s0 stamir/x2s-e5-magnitude-b2-s2 stamir/x2s-e5-taylor-b2-s0 stamir/x2s-e5r-b2-s0 stamir/x2s-e6-b2-s0 stamir/x2s-e7-b2-s2 soheiljafarifard/ph-e2-recipe-s0 soheiljafarifard/ph-e5-magnitude-b2-recipe-s0 soheiljafarifard/ph-e7-b2-recipe-s0 soheiljafarifard/ph-e6-b2-recipe-s0 soheiljafarifard/ph-e5-activation-b2-recipe-s0 soheiljafarifard/ph-e5-taylor-b2-recipe-s0 soheiljafarifard/ph-e5r-b2-recipe-s0 soheiljafarifard/ph-e7u-b2-recipe-s0 soheiljafarifard/ph-e3-w8-s1 soheiljafarifard/ph-e3-w8-s2 soheiljafarifard/ph-e3-w4-s1 soheiljafarifard/ph-e3-w4-s2 soheiljafarifard/r1-e1-e2-test-outcomes soheiljafarifard/e5-mag-act-b2-test-outcomes soheiljafarifard/e2-seed1-adapter soheiljafarifard/e5-mag-b2-seed1 soheiljafarifard/e7-b2-seed1 alexbd79/e3-seed0-handoff alexbd79/e2-seed2-adapter alexbd79/e5-mag-b2-seed2 alexbd79/e7-b2-seed2 stamir/e7-b2-test-outcomes alexbd79/e3-w8-seed1-post-hoc alexbd79/e3-w8-seed2-post-hoc alexbd79/e3-w4-seed1-post-hoc alexbd79/e3-w4-seed2-post-hoc stamir/polypgen-external-set"
analyses recipe seeds refit
```

**Pass lines:** `<part>: <n> outcomes files found, none missing`; per test `<part> <test>: <n> of <n> models equal their committed rows;
0 without committed rows yet`; `<part>: exit 0`. A model whose values differ from its committed rows stops its part before anything is written.

**More pass lines of `refit`:** `refit: the frozen set is attached`; `refit: 10 of 10 models give C(ii)'s committed recall with the full set as
both halves`; the counts of images (6304), registered clusters (1324), joined pairs and the four cluster groups; `refit: 1000 splits; undefined
by ...`. It takes 5 seconds on made-up outcomes of PolypGen's size (10 models, 6,292 images, 1,000 splits). It prints no name of the frozen set.

## 6. What comes back

The zips at the top level of the output and the `===== SUMMARY =====` block, never the full log. **Commit, unchanged:**
`results/exploratory/post_hoc/<label>/` of each model with its run report, then `results/exploratory/post_hoc/<part>.csv` and
`paper/tables/post_hoc_<part>.tex` of each part. None of these files is read by the summaries, the main tables, T6, the comparisons, the
tables per centre or the verdicts (`tests/test_post_hoc_analysis.py`).
