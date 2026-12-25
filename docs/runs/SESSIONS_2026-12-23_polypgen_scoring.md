# Sessions of the PolypGen scoring (RC-X2S), 2026-12-23

**Go, 2026-12-22:** "decided by Soheil and Amir from the freeze's counts (small positives
1,435 overall, 798 without C4), before any model was scored".

**S1 is done** (2026-12-23, every check passed; RC-X2S section 6). Its release digest is committed
(`results/data/polypgen_release_tree.json`), so each later restore must print `(as committed)`.

**S1 to S5 are done: Soheil's 14 models are scored** (2026-12-24: S2 with S3 in one notebook, S4 with S5 in another,
`E1-s0` alone as a top-up; RC-X2S section 6).

**A1 to A5 are done: Amir's 14 models are scored** (2026-12-24, three notebooks: A1 + A2, A3 + A4, and A5). **That
completes the 28.** The comparisons are next: `SESSIONS_2026-12-25_analyses.md`, section 4.
**For two sessions in one notebook,** the block is the first session's, followed by the second's `x2s_row` lines;
`export` and `restore_release` stay once, at the top.

**A dataset's title is not its address.** `x2s_row` takes the address (the name in the dataset's link), which is
the folder Kaggle mounts. E1 seed 0's adapter has the title `e1-seed0-adapter` and the address
`soheiljafarifard/1-seed0-adapter`: with the title in the row, the cell called it not attached although it was.

## 1. The rules of every session

- **Accounts:** Soheil's and Amir's, 14 models each, as RC-X2S section 2a assigns. **None on account 3.**
- **Notebook:** private, a new one per session, never shared or made public.
- **The set is frozen.** The probe pass scores the frozen set; the image-reliance passes and the mask audit
  score the frozen subset of 1,000. The 19 images of `results/data/nonfinite_drop_external.csv` are dropped
  from both. Nothing is redrawn or frozen again.
- **Outcomes** go to the other author only: `MEDCOMPRESS_SHARE_WITH` is set in the cell on its own line,
  and `save_dataset.py` refuses anyone else.
- **Libraries:** the checks of the internal test runs, by `run_card.py`; torchao 0.16.0 or newer, or none.
- **Blinding:** the external rows are test rows. Send the zips and the `===== SUMMARY =====` block, never the
  full log. Results are reported as SHA-256 checks, file lists and row counts.

## 2. Prerequisites, one by one (RC-X2S section 2)

| Prerequisite | State | Where |
|---|---|---|
| Licence and permission | **met** (2026-12-20) | RC-X2 section 6 |
| Centres | **met**: 16 of 46 sequence folders have one, 30 are unknown | `results/data/polypgen_external.json` |
| Overlap | **met**: the dHash count and the held-out filter | `results/data/polypgen_overlap.csv`, `polypgen_heldout_filter.csv` |
| The three freeze files | **met** (`c80c05f`; SHA-256 in RC-X2 section 6) | `results/data/` |
| Digests | **recorded**: set `591667aa...`, subset `6ca5a955...`; each session checks the attached set against them | `results/data/polypgen_external.json` |
| Drop list | **met**: 19 images, SHA-256 `aea56329...`; all 19 are in the frozen set (S1) | `results/data/nonfinite_drop_external.csv` |
| H2's rerun check | **met** (2026-12-15): IDENTICAL, 77 rows, largest difference 0; no override is used | `results/exploratory/rerun/E5_activation_B3_seed0/check.json` |
| Smoke gate | **met**: `run_card.py` finds nothing missing for RC-X2S | `src/medcompress/smoke.py` |
| Go | **met** (2026-12-22) | above |
| Restore step | **met**: `scripts/polypgen.py restore`; the real pack restored in S1 | section 4 |
| Sharing | **met**: account 3's seven are shared with `stamir` (research lead, 2026-12-24) | section 3 |

## 3. The sharing check (first, on each owner's account; CPU, minutes)

RC-X2S section 2a lists 18 datasets not recorded as shared with both `soheiljafarifard` and `stamir`.

- **Two are closed by the records:** `e7-b1-seed0` and `e7-b3-seed0`. Amir's runs of RC-E8 at B1 and B3
  (2026-12-08) verified both as inputs from Soheil's account (`run_report_RC-E8_seed0_B1.md`, `_B3.md`).
- **Seven block a session:** account 3's datasets, which Amir's sessions A2 to A5 read. **Shared with `stamir`**
  (research lead, 2026-12-24). They are model datasets only; nothing of PolypGen goes to account 3.
- **Nine block nothing here:** they are Soheil's own and read in his own sessions. They matter only if a
  model moves to Amir's account.

The command only reads. A `GAP` line names whom to add on the dataset's Sharing tab. Set-up: a private
notebook, CPU, Internet on, the Secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`, no input. First the shared
lines:

```bash
%%bash
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do                                             # GitHub can fail briefly (a 504)
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times (GitHub unreachable); nothing ran; rerun the cell"; exit 1; }
cd medvlm-compression-audit && pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six
# ---- the account's line ----
```

Soheil's line:

```bash
python scripts/check_sharing.py --with stamir 1-seed0-adapter e2-seed1-adapter g2-b2-seed0-pruned-s1a g2-b2-seed0-pruned-s1b g2-b2-seed0-pruned-s5b e7-b1-seed0 e7-b3-seed0 e4-seed0-quantized e7-b2-seed1 e5-mag-b2-seed1 e5-act-b3-seed0-pruned
python scripts/check_sharing.py stamir/polypgen-raw-packed stamir/polypgen-external-set
```

The second line asks whether Soheil's account can read Amir's two PolypGen datasets, which S1 to S5 attach: if
it says `GAP`, Amir adds `soheiljafarifard` and no one else. The owner of `g2-b2-seed0-pruned-s5b` is taken from
the records' text, not from an input path; an `ERROR` for it here means it is on another account.

Account 3's line (its own models only, no PolypGen):

```bash
python scripts/check_sharing.py --with soheiljafarifard,stamir e2-seed2-adapter e3-seed0-handoff e3-seed0-awq g2-b2-seed0-pruned-s2 g2-b2-seed0-pruned-s5 e7-b2-seed2 e5-mag-b2-seed2
```

Amir's line (can his account read what his sessions attach?):

```bash
python scripts/check_sharing.py soheiljafarifard/medcompress-data soheiljafarifard/e0-teacher-adapter soheiljafarifard/e9-seed0-quantized soheiljafarifard/e2-seed0-adapter soheiljafarifard/e10-seed0-adapter soheiljafarifard/g2-b2-seed0-pruned-s4 alexbd79/e3-seed0-handoff alexbd79/e3-seed0-awq alexbd79/g2-b2-seed0-pruned-s2 alexbd79/g2-b2-seed0-pruned-s5 alexbd79/e2-seed2-adapter alexbd79/e7-b2-seed2 alexbd79/e5-mag-b2-seed2
```

**Pass:** each command's last line says `0 gaps, 0 not read`.

## 4. The sessions

**S1 ran alone, first** (the counts-only checks and one model); its real times made the estimates below. One
T4 x2 session counts once against the weekly quota (about 30 h per account).

Every session also attaches `soheiljafarifard/medcompress-data`, `stamir/polypgen-raw-packed` and
`stamir/polypgen-external-set`. Internet on. Secrets: `KAGGLE_USERNAME`, `KAGGLE_KEY`.

**The restore, first in every session.** The pack is written to `/kaggle/temp/polypgen-raw`, never to
`/kaggle/working`, so no PolypGen file reaches the notebook's output.

- **The checks of the cell that packed it:** 26,920 files, no absolute or `..` path, no file written twice,
  each file's SHA-256 against the stored one, the database read-only (`immutable`, `trusted_schema` off), and
  the previews' receipt against `preview_sha256` in `results/data/polypgen_release.json`.
- **Against that committed record, too:** the 3,762 previews are digested again, and the total size must be
  the download's (3,874,764,847 bytes without the receipt).
- **The digest route.** The frozen set's list holds no content hash (its ids are hashes of paths), so S1
  prints one digest: SHA-256 over the sorted (path, file SHA-256) pairs of all 26,920 files. Every later
  session must get the same one. It shows that every model saw the bytes S1 saw. That those are the bytes that
  were frozen rests on the pack's own digests and the two checks above.
- **Space and time (S1):** 3.87 GB, 8.3 min; 2,679 GB still free in `/kaggle/temp`.

| Session | Account | Accelerator | Models (`--only`) | Model inputs | Their time | Plan with | State |
|---|---|---|---|---|---|---|---|
| S1 | Soheil | T4 x2 (one used) | `E2-s0` | `soheiljafarifard/e2-seed0-adapter` | 1.2 h | 1.7 h | done |
| S2 | Soheil | T4 x2 (one used) | `E5-magnitude-B2-s0`, `E5-activation-B2-s0`, `E7-B2-s0`, `E7U-B2-s0` | `soheiljafarifard/e2-seed0-adapter`, `soheiljafarifard/g2-b2-seed0-pruned-s1a`, `soheiljafarifard/g2-b2-seed0-pruned-s1b`, `soheiljafarifard/g2-b2-seed0-pruned-s4`, `soheiljafarifard/g2-b2-seed0-pruned-s5b` | 4.9 h | 5.4 h | done |
| S3 | Soheil | T4 x2 (one used) | `E7-B1-s0`, `E7-B3-s0`, `E5-activation-B3-s0` | `soheiljafarifard/e2-seed0-adapter`, `soheiljafarifard/e7-b1-seed0`, `soheiljafarifard/e7-b3-seed0`, `soheiljafarifard/e5-act-b3-seed0-pruned` | 3.7 h | 4.2 h | done |
| S4 | Soheil | T4 x2 (one used) | `E1-s0`, `E10-s0`, `E4-s0` | `soheiljafarifard/1-seed0-adapter`, `soheiljafarifard/e10-seed0-adapter`, `soheiljafarifard/e4-seed0-quantized` | 3.3 h | 3.8 h | done |
| S5 | Soheil | T4 x2 (one used) | `E2-s1`, `E7-B2-s1`, `E5-magnitude-B2-s1` | `soheiljafarifard/e2-seed1-adapter`, `soheiljafarifard/e7-b2-seed1`, `soheiljafarifard/e5-mag-b2-seed1` | 3.8 h | 4.3 h | done |
| A1 | Amir | T4 x2 (both used) | `E0-s0`, `E9-s0` | `soheiljafarifard/e0-teacher-adapter`, `soheiljafarifard/e9-seed0-quantized` | 3.9 h | 4.4 h | done |
| A2 | Amir | T4 x2 (one used) | `E3-w4-s0`, `E3-w8-s0`, `E3-w8a8-s0`, `E10Q-s0` | `soheiljafarifard/e2-seed0-adapter`, `alexbd79/e3-seed0-handoff`, `soheiljafarifard/e10-seed0-adapter`, `stamir/e10q-seed0` | 4.6 h | 5.1 h | done |
| A3 | Amir | T4 x2 (one used) | `E3-awq_w4-s0`, `E8-B2-s0` | `soheiljafarifard/e2-seed0-adapter`, `alexbd79/e3-seed0-awq`, `soheiljafarifard/g2-b2-seed0-pruned-s4`, `stamir/e8-b2-seed0` | 5.0 h | 5.5 h | done |
| A4 | Amir | T4 x2 (one used) | `E5-taylor-B2-s0`, `E6-B2-s0`, `E5R-B2-s0` | `soheiljafarifard/e2-seed0-adapter`, `alexbd79/g2-b2-seed0-pruned-s2`, `alexbd79/g2-b2-seed0-pruned-s5` | 3.7 h | 4.2 h | done |
| A5 | Amir | T4 x2 (one used) | `E2-s2`, `E7-B2-s2`, `E5-magnitude-B2-s2` | `alexbd79/e2-seed2-adapter`, `alexbd79/e7-b2-seed2`, `alexbd79/e5-mag-b2-seed2` | 3.7 h | 4.2 h | done |

**GPU hours per account:**

| Account | Models | Their time | Plan with |
|---|---|---|---|
| Soheil | 14 | 17.0 h | 19.5 h |
| Amir | 14 | 20.9 h | 23.4 h |
| Both | 28 | 37.8 h | 42.8 h |

By the planning figure each account's sessions fit in one week's quota, if nothing else runs on it. Soheil's
14 models took 15.5 h and their four restores 5.9 to 9.5 min; every model but `E1-s0` (79.4 min, 76.0 estimated)
took less than its estimate.

**How the times are made** (2026-12-23, from S1). S1 measured 73.8 min for E2 seed 0's external test, loading
included, against 132 min estimated. Every other model is that time multiplied by its own internal time over E2
seed 0's:

- **From the tests** where the run report or card gives both test times: the larger of the two ratios (E2 seed
  0: 33.5 min on the test split, 53.5 min on the unfiltered one).
- **From the validation pass** (E2 seed 0: 1,906 s) where no test time is recorded outside the test files:
  E3 `w4`, `w8`, `w8a8`, E9, E10, and E5R, E7 and E7U at B2 seed 0.
- **3B students that are not quantized** never get less than E2's own time.
- `EST` in the blocks is this time in seconds, rounded up to a full minute. S1's block keeps the value it ran
  with. "Plan with" adds 0.5 h per session for the set-up and the restore: 8.3 min of it is measured, the rest
  is a guess. The cell still keeps 45 min spare (`MARGIN`).

| Model | Ratio to E2 seed 0 | Time | `EST` | Basis |
|---|---|---|---|---|
| `E2-s0` | 1 | 73.8 min | 4440 s | measured in S1; used for every 3B student not named below |
| `E1-s0` | 1.03 | 76.0 min | 4560 s | tests, 34.5 and 53.5 min |
| `E2-s1` | 1.07 | 78.9 min | 4740 s | tests, 35.8 and 57.0 min |
| `E3-w4-s0` | 0.97 | 71.9 min | 4320 s | validation, 1,856 s |
| `E3-w8-s0` | 0.98 | 72.4 min | 4380 s | validation, 1,870 s |
| `E3-w8a8-s0` | 1.19 | 88.1 min | 5340 s | validation, 2,275 s |
| `E3-awq_w4-s0` | 3.13 | 231.3 min | 13920 s | tests, 105 and 129 min (the second gives 2.41) |
| `E4-s0` | 1.17 | 86.4 min | 5220 s | tests, 39.2 and 59.6 min |
| `E8-B2-s0` | 0.93 | 68.3 min | 4140 s | tests, 31.0 and 46.8 min |
| `E10-s0` (2B) | 0.47 | 35.0 min | 2160 s | validation, 905 s |
| `E10Q-s0` (2B) | 0.55 | 40.5 min | 2460 s | tests, 18.4 and 27.0 min |
| `E0-s0` (teacher) | 1.35 | 99.4 min | 6000 s | tests, 45.1 and 71.1 min |
| `E9-s0` (teacher) | 1.78 | 131.1 min | 7920 s | validation, 3,385 s |

The comparisons follow the 28: `python scripts/run_card.py --card RC-X2S --only compare`, CPU, either author's
account, with the 28 `x2s-*` datasets attached. They all exist; the cell is in `SESSIONS_2026-12-25_analyses.md`,
section 4.

## 5. The cell

The same cell for every session, with the session's block of section 6 in place of the `ROWS` line. Save
Version, then Save & Run All.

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
DATA=$(python scripts/find_inputs.py data) || exit 1            # stops if the shared data are not attached
SET=$(dirname "$(find /kaggle/input -name external_test.csv | head -1)")
[ -f "$SET/external_test.csv" ] || { echo "STOP: polypgen-external-set is not attached"; exit 1; }
PACKED=$(find /kaggle/input -path '*polypgen-raw-packed*' -name polypgen.sqlite | head -1)
[ -n "$PACKED" ] || { echo "STOP: polypgen-raw-packed is not attached"; exit 1; }
RAW=""                                                          # set by restore_release only
ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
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
restore_release() {   # every session, first; S1 adds --record (research lead, 2026-12-23)
  local TO=/kaggle/temp/polypgen-raw; mkdir -p /kaggle/temp; rm -rf "$TO"
  python scripts/polypgen.py restore --packed "$PACKED" --out "$TO" "$@" 2>&1 | hide | tee -a "$SUMMARY"
  local CODE=${PIPESTATUS[0]}
  [ "$CODE" = 0 ] || { note "restore: exit $CODE; no model was scored"; echo "===== SUMMARY ====="; cat "$SUMMARY"; exit "$CODE"; }
  RAW=$TO
}
first_checks() {   # S1 only, before any model is loaded: counts only (research lead, 2026-12-23)
  row_env checks
  python scripts/polypgen.py scoring-checks --root "$RAW" --private-dir "$SET" --data-root "$DATA" 2>&1 | hide | tee -a "$SUMMARY"
  local CODE=${PIPESTATUS[0]}
  [ "$CODE" = 0 ] || { note "checks: exit $CODE; no model was scored"; echo "===== SUMMARY ====="; cat "$SUMMARY"; exit "$CODE"; }
}
x2s_row() {     # MODEL EST(s) "INPUT DATASETS"
  local KEY=$1 EST=$2 DSETS=$3 SLUG; SLUG=x2s-$(echo "$1" | tr 'A-Z_' 'a-z-')
  [ -n "$RAW" ] || { note "$KEY: not run (the release is not restored)"; return; }
  time_ok "$EST" || { note "$KEY: skipped (not enough of the 12 h left)"; return; }
  row_env "$KEY"
  local FROM; FROM=$(from_list $DSETS)
  [ -n "$FROM" ] || { note "$KEY: not run (one of: $DSETS is not attached)"; return; }
  echo "== $KEY: $FROM"
  timeout -k 60 "$(stop_in)" python scripts/run_card.py --card RC-X2S --only "$KEY" --external-images "$RAW" \
    --external-set "$SET" --data-root "$DATA" --out "$R" $FROM --save-dataset "$SLUG" 2>&1 | hide | tee "$R/card.txt"
  local CODE=${PIPESTATUS[0]}
  for Z in "$R"/results_*.zip; do [ -f "$Z" ] && cp "$Z" "/kaggle/working/${KEY}_$(basename "$Z")"; done
  local D; D=$(grep -o "DATASET [A-Z]*" "$R/card.txt" | tail -1)
  note "$KEY: exit $CODE (124 = stopped before the 12 h); $SLUG: ${D:-no DATASET line}"
  grep -E "^- Outcome:|^- Saved as a dataset|^ +- external test .* min, |^external_test: dropped" "$R/card.txt" | sort -u | sed 's/^/    /' | tee -a "$SUMMARY"   # counts and times; no result
  [ "$D" = "DATASET OK" ] && rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"   # saved: free the disk
}
# ---- ROWS (section 6) ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Pass lines.**

- **The restore:** `release restored: 26920 files, 3.87 GB, <min> min; <GB> GB still free there`; `previews and
  total size: as in the committed release record`; `release digest: 242bf0e5... (as committed)`; `RESTORE OK`.
  Exit 5: send the lines and wait.
- **S1's checks:** `frozen set: 6323 images, digests as committed; 19 on the non-finite list, all in the set;
  6304 are scored`; the sizes after the drop, overall and for `:without_C4`, `:C4` and `:unknown`; the
  number of our images per split (none may be 0); the frozen images within 4 dHash bits of
  one of ours (`train`, `val`, `test`, `val or test`), each with its share of the frozen set: reported,
  whatever the count (reading of 2026-12-23); `SCORING CHECKS OK`. Exit 5: something is wrong or could
  not be counted, and no model was scored: send the lines and wait.
- **Each model:** `external_test: dropped 19 non-finite image(s) (19 rows) for every arm: 6323 -> 6304
  images`; `<model>: exit 0`; `DATASET OK`; a `SHARE OK` naming the other author only.
- **S1 also gave** `polypgen_release_tree.json` (files, bytes, digest), committed unchanged in `results/data/`.
- **Send:** the zips at the top level of the output and the summary. **Commit** (unchanged): each model's
  `metrics_external.csv`, `metrics_external_intervals.json` and run report. Not the card log. Every session's
  report has the same file name, so it is committed as `run_report_RC-X2S_<model>.md`. The session's
  `environment.json` is committed beside the model's external files as `environment_external_<model>.json`
  (research lead, 2026-12-24), never over the model's internal `environment.json`.

**Where the sizes after the drop are written.** Each model's `metrics_external.csv` holds the images dropped,
the images before and after, and the subset's size after the drop (`reliance_subset_images`). The positives,
negatives, small positives and clusters, and every size per group, were printed only by S1's checks; they
are in RC-X2S section 6, for the paper's denominators.

## 6. The blocks

**S1, Soheil: done 2026-12-23** (the block as it ran). Saved `x2s-e2-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=stamir   # the outcomes: the other author only
restore_release --record /kaggle/working/polypgen_release_tree.json
first_checks
x2s_row E2-s0 7920 "e2-seed0-adapter"
```

**S2, Soheil: done 2026-12-24.** Saved `x2s-e5-magnitude-b2-s0`, `x2s-e5-activation-b2-s0`, `x2s-e7-b2-s0`, `x2s-e7u-b2-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=stamir   # the outcomes: the other author only
restore_release
x2s_row E5-magnitude-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s1a"
x2s_row E5-activation-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s1b"
x2s_row E7-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s4"
x2s_row E7U-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s5b"
```

**S3, Soheil: done 2026-12-24.** Saved `x2s-e7-b1-s0`, `x2s-e7-b3-s0`, `x2s-e5-activation-b3-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=stamir   # the outcomes: the other author only
restore_release
x2s_row E7-B1-s0 4440 "e2-seed0-adapter e7-b1-seed0"
x2s_row E7-B3-s0 4440 "e2-seed0-adapter e7-b3-seed0"
x2s_row E5-activation-B3-s0 4440 "e2-seed0-adapter e5-act-b3-seed0-pruned"
```

**S4, Soheil: done 2026-12-24**, `E1-s0` alone in a top-up. Saved `x2s-e1-s0`, `x2s-e10-s0`, `x2s-e4-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=stamir   # the outcomes: the other author only
restore_release
x2s_row E1-s0 4560 "1-seed0-adapter"
x2s_row E10-s0 2160 "e10-seed0-adapter"
x2s_row E4-s0 5220 "e4-seed0-quantized"
```

**S5, Soheil: done 2026-12-24.** Saved `x2s-e2-s1`, `x2s-e7-b2-s1`, `x2s-e5-magnitude-b2-s1`.

```bash
export MEDCOMPRESS_SHARE_WITH=stamir   # the outcomes: the other author only
restore_release
x2s_row E2-s1 4740 "e2-seed1-adapter"
x2s_row E7-B2-s1 4440 "e2-seed1-adapter e7-b2-seed1"
x2s_row E5-magnitude-B2-s1 4440 "e2-seed1-adapter e5-mag-b2-seed1"
```

**A1, Amir: done 2026-12-24.** Saved `x2s-e0-s0`, `x2s-e9-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # the outcomes: the other author only
restore_release
x2s_row E0-s0 6000 "e0-teacher-adapter"
x2s_row E9-s0 7920 "e0-teacher-adapter e9-seed0-quantized"
```

**A2, Amir: done 2026-12-24.** Saved `x2s-e3-w4-s0`, `x2s-e3-w8-s0`, `x2s-e3-w8a8-s0`, `x2s-e10q-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # the outcomes: the other author only
restore_release
x2s_row E3-w4-s0 4320 "e2-seed0-adapter e3-seed0-handoff"
x2s_row E3-w8-s0 4380 "e2-seed0-adapter e3-seed0-handoff"
x2s_row E3-w8a8-s0 5340 "e2-seed0-adapter e3-seed0-handoff"
x2s_row E10Q-s0 2460 "e10-seed0-adapter e10q-seed0"
```

**A3, Amir: done 2026-12-24.** Saved `x2s-e3-awq-w4-s0`, `x2s-e8-b2-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # the outcomes: the other author only
restore_release
x2s_row E3-awq_w4-s0 13920 "e2-seed0-adapter e3-seed0-awq"
x2s_row E8-B2-s0 4140 "e2-seed0-adapter g2-b2-seed0-pruned-s4 e8-b2-seed0"
```

**A4, Amir: done 2026-12-24.** Saved `x2s-e5-taylor-b2-s0`, `x2s-e6-b2-s0`, `x2s-e5r-b2-s0`.

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # the outcomes: the other author only
restore_release
x2s_row E5-taylor-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s2"
x2s_row E6-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s2"
x2s_row E5R-B2-s0 4440 "e2-seed0-adapter g2-b2-seed0-pruned-s5"
```

**A5, Amir: done 2026-12-24.** Saved `x2s-e2-s2`, `x2s-e7-b2-s2`, `x2s-e5-magnitude-b2-s2`.

```bash
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # the outcomes: the other author only
restore_release
x2s_row E2-s2 4440 "e2-seed2-adapter"
x2s_row E7-B2-s2 4440 "e2-seed2-adapter e7-b2-seed2"
x2s_row E5-magnitude-B2-s2 4440 "e2-seed2-adapter e5-mag-b2-seed2"
```

## 7. What only Kaggle shows

Nothing is open: all 28 models ran. Amir's 14 took 18.0 h (20.9 h estimated). `E3-awq_w4-s0` took 92.5 min
against 231.3 estimated.
