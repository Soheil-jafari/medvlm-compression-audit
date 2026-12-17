# Sessions of the amendment of 2026-12-13: seed noise and H2's arm

Written 2026-12-13 for the research lead's review; **nothing runs before that review.** The
amendment (pre-registration section 10; `docs/decisions/seed_noise_h2_external_2026-12-13.md`;
the cards read `configs/preregistration/amendment_2026-12-13.yaml`) allows, after the futility
stop: seeds 1 and 2 of E2, E7 at B2 and E5 magnitude at B2 (the yardstick of item 12.6, their
own exploratory 3-seed rows), and E5 activation B3 seed 0 again with its model saved (H2's arm
on the external test). Every other seed-1 or seed-2 run is still refused by the cards.

## 1. What each session runs (checked against the code with `run_card.py --dry-run`)

| Row | Card call | Steps | Hand-offs saved (one dataset) |
|---|---|---|---|
| E2-s1, E2-s2 | `--card RC-E2 --seed k` | train, validation, benchmark, test, unfiltered test, calibration check of seed k (`check_calibration.py --exp E3 --seed k --size 128`) | `E2_seed<k>_adapter`, `E2_seed<k>_outcomes` |
| E5A-B3-rerun | `--card RC-E5 --seed 0 --variant activation --budget B3` | the whole run (scoring, pruning, recovery, validation, benchmark: no pruned model is attached), then the reproduction check (`h2_rerun_check.py`, CPU) | `E5_seed0_activation_B3_rerun_pruned`, `E5_seed0_activation_B3_rerun_outcomes` |
| E7-B2-s1, E7-B2-s2 | `--card RC-E7 --seed k` (B2 only) | run E7 B2 seed k (its own scoring with E2 seed k), test, unfiltered test | `E7_seed<k>_pruned`, `E7_seed<k>_outcomes` |
| E5M-B2-s1, E5M-B2-s2 | `--card RC-E5 --seed k --variant magnitude --budget B2` | run E5 magnitude B2 seed k, test, unfiltered test | `E5_seed<k>_magnitude_B2_pruned`, `E5_seed<k>_magnitude_B2_outcomes` |

- **E7 and E5 of seed k read E2 seed k's adapter** (`Need("adapter", Run("E2", k))`); the budget
  reference stays E2 seed 0 for every seed (`budgets.reference_report(..., seed=0)`).
- **E2's seeds score their own tests** in their own session: RC-R1 reads E2's seeds only
  without the futility stop, and needs the teacher and two GPUs.
- **The calibration lists** `results/calibration/seed1_replaced.csv` and `seed2_replaced.csv`
  come from the round-1 zips and **must be committed before round 2**: E7's criterion reads its
  128 calibration images only after the check of its seed is committed (`require_check`). E5
  magnitude reads no data.
- **The rerun never changes a committed row.** It writes over the clone's copy of
  `results/E5/activation/B3/seed0/`; the check then compares the rerun's validation rows
  (recomputed from its own `outcomes.npz`) with the committed `metrics.csv` as git `HEAD` holds
  it, moves every file the rerun wrote to `results/exploratory/rerun/E5_activation_B3_seed0/`
  and puts the committed files back. Its `check.json` records rows compared, the largest
  difference (validation), whether `removal.json` is byte-identical, and the rule of item 2.
  The internal tests are not repeated. The rerun's outcomes dataset is **never attached with
  `e5-act-b3-seed0`** (RC-C1 and RC-EX1 keep that one; two copies of one run stop them).
- **Two seeds stop RC-C1.** Stage 09 refuses an arm with 2 seeds (`check_seed_count`), so RC-C1
  waits until both seeds of an arm are there, or runs with neither.

## 2. Estimates and dataset sizes

| Row | Account | Inputs (by name) | Estimate | Dataset | Expected size |
|---|---|---|---|---|---|
| E2-s1 | Soheil, round 1 | `medcompress-data`, `e0-teacher-cache` | about 7.2 h (training 4.7 h, validation 0.5 h, tests 1.4 h, calibration check and setup about 0.5 h; seed 0's times) | `e2-seed1-adapter` | about 0.06-0.12 GB (the adapter: LoRA r16 on the decoder projections, about 30 M parameters; no size was recorded for seed 0's, so an estimate) plus the outcomes (a few MB) |
| E5A-B3-rerun | Soheil, round 1, after E2-s1 | `medcompress-data`, `e0-teacher-cache`, `e2-seed0-adapter` | about 2.6 h (seed 0's run took 144.4 min) | `e5-act-b3-seed0-pruned` | about 5.17 GB (2,586,771,456 parameters x 2 bytes) plus a few MB |
| E2-s2 | account 3, round 1 | `medcompress-data`, `e0-teacher-cache` | about 7.2 h | `e2-seed2-adapter` | as E2-s1 |
| E7-B2-s1 | Soheil, round 2 | `medcompress-data`, `e0-teacher-cache`, `e2-seed1-adapter` | about 5.5 h (scoring about 98 min, run about 158 min, tests about 72 min) | `e7-b2-seed1` | about 6.03 GB (3,015,362,816 parameters x 2 bytes; RC-G2 reported 6.03 GB) |
| E5M-B2-s1 | Soheil, round 2, after E7-B2-s1 | `medcompress-data`, `e0-teacher-cache`, `e2-seed1-adapter` | about 4.8 h (run 206 min, tests 83 min) | `e5-mag-b2-seed1` | about 6.00 GB (3,002,007,552 x 2 bytes; RC-G2 reported 5.95 GB) |
| E7-B2-s2, E5M-B2-s2 | account 3, round 2 | as seed 1, with `e2-seed2-adapter` | as seed 1 | `e7-b2-seed2`, `e5-mag-b2-seed2` | as seed 1 |

Round 2 is about 10.3 h a notebook: the second row starts only if its estimate plus 45 min fits
(E5 magnitude after E7: about 4.8 + 0.75 h of the 6.5 h left), and both rows stop 10 min
before the 12 h. A row that is skipped or stopped runs alone in a later notebook.

**Sharing.** `MEDCOMPRESS_SHARE_WITH` lists the other two accounts, never the owner: Soheil's
notebooks `stamir,alexbd79`; account 3's `soheiljafarifard,stamir`.

## 3. The cell

Each notebook: GPU T4 x2 (one T4 is used), Internet on, the Secrets `KAGGLE_USERNAME`,
`KAGGLE_KEY` and `MEDCOMPRESS_SHARE_WITH` on; the inputs of its rows attached and nothing else;
this cell as the only cell, with the `ROWS` block of section 4; Save Version, then Save & Run
All. **Never run a notebook twice**: a second run trains or prunes again. Send every zip at the
top level of the output and the `===== SUMMARY =====` block, never the full log.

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
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
echo "$ALL"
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
card_row() {    # ROW EST(s) SLUG "INPUT DATASETS" -- then the run_card.py arguments
  local ROW=$1 EST=$2 SLUG=$3 DSETS=$4; shift 4
  time_ok "$EST" || { note "$ROW: skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  local FROM; FROM=$(from_list $DSETS)
  [ -n "$FROM" ] || { note "$ROW: not run (one of: $DSETS is not attached)"; return; }
  echo "== $ROW: $FROM"
  timeout -k 60 "$(stop_in)" python scripts/run_card.py "$@" --out "$R" $FROM --save-dataset "$SLUG" 2>&1 | tee "$R/card.txt"
  local CODE=${PIPESTATUS[0]}
  for Z in "$R"/results_*.zip; do [ -f "$Z" ] && cp "$Z" "/kaggle/working/${ROW}_$(basename "$Z")"; done
  local D; D=$(grep -o "DATASET [A-Z]*" "$R/card.txt" | tail -1)
  note "$ROW: exit $CODE (124 = stopped before the 12 h); $SLUG: ${D:-no DATASET line}"
  du -sh "$R"/handoff/* 2>/dev/null | sed "s#$R/##; s/^/    size /" | tee -a "$SUMMARY"   # against the expected sizes
  du -sh /kaggle/working 2>/dev/null | sed "s/^/    working disk /" | tee -a "$SUMMARY"   # against Kaggle's 20 GB
  grep -E "^- Outcome:|^- Saved as a dataset|rows compared, largest difference|^removal.json|^IDENTICAL|^DIFFERENT|rerun files to|images checked|GB\); make it|not written yet" "$R/card.txt" \
    | grep -v "^test" | sed -E 's/, [0-9]+ parse failures//; s/ \[[^]]*\]//g; s/^/    /' | tee -a "$SUMMARY"   # validation and counts; no sample id
  [ "$D" = "DATASET OK" ] && rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"   # saved: free the disk
}
# ---- ROWS (section 4) ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

The summary prints, per row: the exit code, the `DATASET` line, the size of each hand-off folder
(compare with section 2: a missing model shows as a missing or tiny folder, and as a "not
written yet" line), the disk used under `/kaggle/working`, the report's `- Outcome:` and
`- Saved as a dataset` lines (the save's result or reason, and its `SHARE` line), the
calibration check's counts and, for the rerun, its reproduction check (validation rows only).
(2026-12-15: the grep had `^Outcome:`, but the report prints `- Outcome: ...`, so no round-1
summary showed it.)

**If the rerun row fails** (any exit other than 0), its zip may hold the rerun's files at the
committed paths `results/E5/activation/B3/seed0/` (the run step stopped before the check put the
committed files back). They are never copied over the committed run: only
`results/exploratory/rerun/` is taken from that zip, and the row runs again in a later notebook.

**If the rows differ**, the clone still holds seed 0's committed `removal.json`, so a later card
that loads the rerun's model by the committed removal set (`require_pruned_matches_removal`)
refuses it when the two removal sets differ; the external-test card reads the rerun's own
`removal.json` from `results/exploratory/rerun/` (to be built with PolypGen part B).

## 4. The four notebooks (paste the block in place of `# ---- ROWS (section 4) ----`)

**Round 1, Soheil: E2 seed 1, then the E5 activation B3 rerun (about 9.8 h).** Attach
`medcompress-data`, `e0-teacher-cache`, `e2-seed0-adapter`. `MEDCOMPRESS_SHARE_WITH` =
`stamir,alexbd79`. Saves `e2-seed1-adapter` (about 0.1 GB) and `e5-act-b3-seed0-pruned` (about
5.2 GB).

```bash
card_row E2-s1 26000 e2-seed1-adapter "e0-teacher-cache" --card RC-E2 --seed 1
card_row E5A-B3-rerun 9400 e5-act-b3-seed0-pruned "e0-teacher-cache e2-seed0-adapter" \
  --card RC-E5 --seed 0 --variant activation --budget B3
```

**Round 1, account 3 (alexbd79): E2 seed 2 (about 7.2 h).** Attach `medcompress-data`,
`e0-teacher-cache`. `MEDCOMPRESS_SHARE_WITH` = `soheiljafarifard,stamir`. Saves
`e2-seed2-adapter` (about 0.1 GB).

```bash
card_row E2-s2 26000 e2-seed2-adapter "e0-teacher-cache" --card RC-E2 --seed 2
```

**Between the rounds:** the round-1 zips committed (the calibration lists of seeds 1 and 2 with
them) and both adapter datasets shared. Round 2 clones the commit that holds them.

**Round 2, Soheil: E7 B2 seed 1, then E5 magnitude B2 seed 1 (about 10.3 h).** Attach
`medcompress-data`, `e0-teacher-cache`, `e2-seed1-adapter`. `MEDCOMPRESS_SHARE_WITH` =
`stamir,alexbd79`. Saves `e7-b2-seed1` (about 6.0 GB) and `e5-mag-b2-seed1` (about 6.0 GB).

```bash
card_row E7-B2-s1 19800 e7-b2-seed1 "e0-teacher-cache e2-seed1-adapter" --card RC-E7 --seed 1
card_row E5M-B2-s1 17300 e5-mag-b2-seed1 "e0-teacher-cache e2-seed1-adapter" \
  --card RC-E5 --seed 1 --variant magnitude --budget B2
```

**Round 2, account 3 (alexbd79): E7 B2 seed 2, then E5 magnitude B2 seed 2 (about 10.3 h).**
Attach `medcompress-data`, `e0-teacher-cache`, `e2-seed2-adapter`. `MEDCOMPRESS_SHARE_WITH` =
`soheiljafarifard,stamir`. Saves `e7-b2-seed2` and `e5-mag-b2-seed2` (about 6.0 GB each).

```bash
card_row E7-B2-s2 19800 e7-b2-seed2 "e0-teacher-cache e2-seed2-adapter" --card RC-E7 --seed 2
card_row E5M-B2-s2 17300 e5-mag-b2-seed2 "e0-teacher-cache e2-seed2-adapter" \
  --card RC-E5 --seed 2 --variant magnitude --budget B2
```

## 5. What only Kaggle shows

The times (seed 0's are the estimates), the disk with a 6 GB model and its hard-linked hand-off,
whether seed k's training fits one session as seed 0's did, and the dataset sizes.

## 6. Round 1 received (2026-12-15)

Committed unchanged, SHA-256 checked, no test number read (row counts only).

| Zip (SHA-256) | Committed | Rows |
|---|---|---|
| `E2-s1_results_RC-E2_seed1.zip` (`ec6ae256baf5759c333f39797e3286f32a691e47df450327683042e09ee6ca7c`) | `results/E2/nobudget/seed1/` (6 files), `results/calibration/seed1_replaced.csv`, `docs/runs/reports/run_report_RC-E2_seed1.md` | `metrics.csv` 123, both test files 119, `efficiency.csv` 13; calibration list 3 (1 checked size, 2 replaced) |
| `E2-s2_results_RC-E2_seed2.zip` (`b89d92db8412725399422877b8c148357e82f41bdf0e2013fee4ccc2c43f916c`) | `results/E2/nobudget/seed2/` (6 files), `results/calibration/seed2_replaced.csv`, `docs/runs/reports/run_report_RC-E2_seed2.md` | as seed 1; calibration list 2 (1 checked size, 1 replaced) |
| `E5A-B3-rerun_results_RC-E5_seed0_activation_B3.zip` (`c14221facca99d72473aaca9d501feeb42564d7a56aaf78c84cba4d15f7cdf8a`) | only `results/exploratory/rerun/E5_activation_B3_seed0/` (5 files; the zip holds nothing under `results/E5/`) | `metrics.csv` 120, `efficiency.csv` 13, `budget_search.csv` 8 |

- **Calibration checks:** seed 1, 130 images checked, 2 replaced; seed 2, 129 checked, 1
  replaced; the first 128 finite in both (the card logs). Round 2's E7 reads them
  (`require_check`).
- **The rerun is IDENTICAL.** `check.json`: 77 validation rows compared, largest difference 0.0
  (tolerance 1e-9), no recomputed row missing from the committed file, `removal.json`
  byte-identical. The 77 are every probe-suite row of the committed `metrics.csv` (120 rows):
  the other 43 are rows the check never recomputes (pruning, recovery, budget, free-text,
  image-reliance and mask-audit rows, `n_probes` and `evaluation_seconds`), checked by running
  the evaluation's row builder on synthetic outcomes against the committed names. By item 2 of
  the amendment the rerun's model is the seed-0 model. Its benchmark peak, 5,273,623,712 bytes,
  is under the B3 target x 1.03 (5,274,812,717). The rerun's run report is not committed (only
  the rerun folder, as section 1 says).
- **The rerun's dataset was not saved.** The card log, right after the check:
  `saving 5 files (5.17 GB) ... as e5-act-b3-seed0-pruned`, `logged in as soheiljafarifard
  (legacy key)`, then a traceback ending `requests.exceptions.HTTPError: 401 Client Error:
  Unauthorized for url: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDatasetStatus`,
  raised in `kaggle_dataset.dataset_exists` after the login check had passed. The report says
  `Saved as a dataset (--save-dataset): FAILED (e5-act-b3-seed0-pruned): exit code 1`. Why
  Kaggle answered 401 there is not known (E2-s1's save in the same notebook, same key and
  client, went through). Fixed (2026-12-15): a 401 for the new name after a working login is
  read as the 403 already was (not visible; Kaggle's refusal of an existing name at creation
  stays the guard), and `save_dataset.py` now ends any failure with `DATASET ERROR: <type>:
  <message>`; the card's report gives the last output line when there is no `DATASET` line. The
  hand-off is in the notebook version's output: the cell below saves it.
- **Sharing:** `e2-seed1-adapter`: `SHARE: not shared (MEDCOMPRESS_SHARE_WITH unset)`;
  `alexbd79/e2-seed2-adapter`: `SHARE OK shared (read) with soheiljafarifard, alexbd79` (account
  3's secret lists itself, not `stamir`). Round 2 reads each account's own adapter, so neither
  blocks it; for round 2, Soheil's secret is `stamir,alexbd79` and account 3's
  `soheiljafarifard,stamir` (section 2).
- **Summaries:** E2 now has three seeds, so `results/summary/by_arm.csv` gives E2's rows as
  three-seed rows (tier `3 seeds`), and the tables built from it changed with them, the main
  table's reference row included; no other arm's row changed.

**Disk if a round-2 save fails.** A row's model is on disk once: stage 05 saves the pruned model
(about 6.0 GB: 6.03 GB for E7 B2, 6.00 GB for E5 magnitude B2, section 2), the hand-off
hard-links it and the card drops the checkpoint-side names; the recovery's resume state
(adapter, optimizer, progress) is removed once the model is saved, and the packing for the
upload is on `/kaggle/temp`. If the first row's save fails, its hand-off stays (about 6.0 GB,
needed for the by-hand save) while the second row writes its own (about 6.0 GB): about 12 GB
plus the rows' small files, under the 20 GB of `/kaggle/working` (the figure as commonly quoted;
`utils/disk.py`). Not measured here: the rows' cache folders and logs; the summary now prints
the disk used. The cell needs no change for this.

**Cell: save the rerun's hand-off by hand (Soheil's account; CPU; Internet on; Secrets on; no
input).** `SRC` is the notebook version that ran round 1 (owner/notebook/version).

```bash
%%bash
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times"; exit 1; }
cd medvlm-compression-audit && echo "commit: $(git log -1 --format=%H)"
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six
SRC=OWNER/NOTEBOOK/VERSION        # the version of Soheil's round-1 notebook
DL=/kaggle/working/download_rerun; rm -rf "$DL"; mkdir -p "$DL"
python - "$SRC" "$DL" ".*rows/E5A-B3-rerun/handoff/" <<'PY' || exit 1
import subprocess, sys
sys.path.insert(0, "src")
from medcompress.utils.kaggle_dataset import DatasetError, load_credentials
src, out, pattern = sys.argv[1:4]
try:
    load_credentials()   # the Kaggle Secrets, into this process only; never printed
except DatasetError as exc:
    sys.exit(f"STOP: {exc}")
usage = subprocess.run(["kaggle", "kernels", "output", "-h"], capture_output=True, text=True)
usage = usage.stdout + usage.stderr
if "--file-pattern" not in usage:
    sys.exit("STOP: this Kaggle client has no --file-pattern for 'kernels output'; nothing downloaded")
cmd = ["kaggle", "kernels", "output", src, "-p", out, "--file-pattern", pattern]
cmd += ["--page-size", "200"] if "--page-size" in usage else []
code = subprocess.call(cmd)
if code:
    sys.exit(f"STOP: kaggle kernels output exited {code} (is {src} this account's, with that version?)")
PY
H=$(find "$DL" -type d -path "*rows/E5A-B3-rerun/handoff" | head -1)
[ -n "$H" ] || { echo "STOP: no rows/E5A-B3-rerun/handoff in $SRC"; exit 1; }
ls -lR "$H" | grep -v "^total"                                   # names and sizes only
for B in "$H"/*/; do python scripts/handoff.py verify "$B" || exit 1; done
MEDCOMPRESS_SHARE_WITH=stamir,alexbd79 python scripts/save_dataset.py --name e5-act-b3-seed0-pruned --src "$H"
```

Send back the `ls` lines, the two verify lines and the `DATASET` and `SHARE` lines.

This cell is now the **fallback** (research lead, 2026-12-17); section 7 has the simpler one.

## 7. Who runs what from here (research lead, 2026-12-17)

| What | Account | Cell | `MEDCOMPRESS_SHARE_WITH` |
|---|---|---|---|
| Round 2, seed 1 (E7 B2, then E5 magnitude B2) | Soheil | sections 3 and 4 | `stamir,alexbd79` |
| Round 2, seed 2 (E7 B2, then E5 magnitude B2) | account 3 | sections 3 and 4 | `soheiljafarifard,stamir` |
| F8 (E6 + the recovery data), alone | **Amir** (before: account 3) | completion page, end of section 7; same cell, same inputs | `soheiljafarifard,alexbd79` |
| The rerun's model, `e5-act-b3-seed0-pruned` | Soheil, CPU | below | `stamir,alexbd79` |
| E4, evaluation only, then PS3 | Soheil | RC-E4 card, section 7 | `stamir,alexbd79` |
| PolypGen part A | Amir, CPU | RC-X2 card, section 3b | set in the cell |

**Sharing by hand.** Soheil: `e2-seed1-adapter` with `stamir` and `alexbd79`. Account 3: `stamir`
on `e2-seed2-adapter`, `fbrf-e5-magnitude-seed0` and `fbrf-e5r-seed0`, and its secret changed to
`soheiljafarifard,stamir` before round 2.

**Cell: save the rerun's model from the notebook's output (Soheil; CPU; Internet on; Secrets
on).** Input: the round-1 notebook (Add Input, Your Work, Notebooks), **before that notebook gets a
newer version**, and nothing else. `--src` may be read-only: `save_dataset.py` only reads it, and
packs its copy in `/kaggle/temp/save_dataset` (about 5.5 GB free needed there); `handoff.py verify`
only reads too.

```bash
%%bash
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times"; exit 1; }
cd medvlm-compression-audit && echo "commit: $(git log -1 --format=%H)"
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six
H=$(find /kaggle/input -type d -path "*rows/E5A-B3-rerun/handoff" | head -1)
[ -n "$H" ] || { echo "STOP: no rows/E5A-B3-rerun/handoff under /kaggle/input: use the cell of section 6"; exit 1; }
N=$(find "$H" -mindepth 2 -maxdepth 2 -name bundle_manifest.json | wc -l)
[ "$N" = 2 ] || { echo "STOP: $N hand-offs in $H, expected 2 (the pruned model and the outcomes)"; exit 1; }
ls -lR "$H" | grep -v "^total"                                   # names and sizes only
for B in "$H"/*/; do python scripts/handoff.py verify "$B" || exit 1; done
MEDCOMPRESS_SHARE_WITH=stamir,alexbd79 python scripts/save_dataset.py --name e5-act-b3-seed0-pruned --src "$H"
```

Send back the `ls` lines, the two verify lines and the `DATASET` and `SHARE` lines.

**E2's row in the tables (research lead, 2026-12-17; item 1 of the amendment applied).** Section 6's
"Summaries" line is superseded: every row of the main table and its companions is seed 0 again,
E2's reference row included. The 3-seed rows have their own exploratory table,
`paper/tables/appendix_seeds.tex`, filled by RC-C1 (after round 2); it shows `--` until then.
`results/summary/*.csv` keep every seed.

## 8. Round 2 received (2026-12-17)

All four rows ended "all steps ok". Committed unchanged, SHA-256 checked file by file, no test number
read (row counts only). Account 3 ran seed 2, Soheil seed 1.

| Zip (SHA-256) | Committed (files) | Rows |
|---|---|---|
| `E7-B2-s1_results_RC-E7_seed1.zip` (`2d32fb1881e63d4b185d5750bf0816c18d523b6a740cfe041b8e54b06663b348`) | `results/E7/B2/seed1/`, `results/E7/nobudget/seed1/`, the run report (16) | `metrics.csv` 134, both test files 119, `efficiency.csv` 13, `budget_search.csv` 13, `removal_by_layer.csv` 36, `unit_scores.csv` 3,204, `unit_effects.csv` 9,612 |
| `E7-B2-s2_results_RC-E7_seed2.zip` (`2b2ea31a65cebe13380161f4298ff3be6f07599af121ee4ac503f7da7ff22eb5`) | the same for seed 2 (16) | as seed 1 |
| `E5M-B2-s1` (`b6d76a699996ef1b62710d465a31caf22958c5772f237b8f6d1793e346597ac4`) | `results/E5/magnitude/B2/seed1/`, `results/E5/magnitude/nobudget/seed1/`, the run report (14) | `metrics.csv` 135, both test files 119, `efficiency.csv` 13, `budget_search.csv` 8, `removal_by_layer.csv` 36, `unit_scores.csv` 3,204 |
| `E5M-B2-s2` (`3dfcbcd15d7dcbafd40abce40e016d467daca7725b74bfa4603a1b71c13b899a`) | the same for seed 2 (14) | as seed 1 |

Every file has the metric names of seed 0's file, none missing and none extra.

- **Datasets:** `e7-b2-seed1`, `e5-mag-b2-seed1` (Soheil), `alexbd79/e7-b2-seed2`,
  `alexbd79/e5-mag-b2-seed2`; 7 files each, `DATASET OK` with names and sizes checked.
- **Account 3's two reports say FAILED, but the datasets are saved.** After `DATASET OK` both logs end
  with `The following collaborator usernames don't exist: "Stamir"`. So it was the share step: the
  secret spells the name with a capital S. Neither the log nor the run report gives the
  exit code (the report quotes the `DATASET OK` line in its place); the client's source
  (2.2.5) prints that line and calls `exit(1)`, which the script did not catch. Nobody is confirmed
  to have access. **By hand:** account 3 shares both datasets with `soheiljafarifard` and `stamir`
  and changes the secret to `soheiljafarifard,stamir`.
- **Fixed (2026-12-17):** names in `MEDCOMPRESS_SHARE_WITH` are lower-cased; a share failure prints
  `SHARE ERROR: <reason>; the dataset is saved; share <dataset> on Kaggle by hand` and ends with exit
  0; the report says "saved, not shared" with the reason. Tests: `tests/test_kaggle_dataset.py`,
  `tests/test_cards.py`.
- **Soheil's two datasets** were not shared either: `SHARE: not shared (MEDCOMPRESS_SHARE_WITH
  unset)`. RC-C1 runs on his account, so only the others' access is missing.
- **Budget band:** E7 B2 seed 1's benchmark peak, 6,132,438,176 bytes, is 221,000 bytes (0.0036 %)
  above target x 1.03. Flagged as E7 B1 seed 0's was (`docs/decisions/budget_band_2026-11-28.md`,
  written for that run). **Confirmed by the research lead (2026-12-18): flagged with the dagger, as E7
  B1's, under the 0.1 % rule.** The other three are under it. The lower-casing fix below is accepted
  (same day); account 3's secret was fixed by hand on Kaggle.
- **Summaries:** regenerated, identical on both pandas versions. The flag above first marked E7's
  seed-0 rows in the main and the ablation table too, because it was kept per arm and budget; it is
  now kept per run. Both tables and `numbers.tex` are then byte-identical to their version before
  round 2; the tables that list runs (compute, updates, protected layers, budget match) and the two
  summary files gained the new runs' rows.
- **The 3-seed table (RC-C1) cannot run yet:** `docs/runs/RC-C1_paired_comparisons.md`, section 2a,
  names what is missing.
