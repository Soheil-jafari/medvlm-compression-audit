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
  grep -E "^Outcome:|rows compared, largest difference|^removal.json|^IDENTICAL|^DIFFERENT|rerun files to|images checked|GB\); make it|not written yet" "$R/card.txt" \
    | grep -v "^test" | sed -E 's/, [0-9]+ parse failures//; s/ \[[^]]*\]//g; s/^/    /' | tee -a "$SUMMARY"   # validation and counts; no sample id
  [ "$D" = "DATASET OK" ] && rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"   # saved: free the disk
}
# ---- ROWS (section 4) ----

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

The summary prints, per row: the exit code, the `DATASET` line, the size of each hand-off folder
(compare with section 2: a missing model shows as a missing or tiny folder, and as a "not
written yet" line), the card's `Outcome:` line, the calibration check's counts and, for the
rerun, its reproduction check (validation rows only).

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
