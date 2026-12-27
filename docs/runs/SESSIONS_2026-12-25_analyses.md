# Sessions of the CPU analyses (RC-C1, RC-FU1, RC-EX1, and RC-X2S's comparisons), 2026-12-25

Two private notebooks on Soheil's account, no GPU, Internet on, no Secrets:

| Notebook | Runs | Can start |
|---|---|---|
| **A** (section 3) | RC-C1, then RC-FU1, then RC-EX1: the internal tests | **done** (2026-12-27), as two notebooks: A1 (RC-C1 and RC-FU1, 45 datasets, at `c19a212`) and A2 (RC-EX1, 50 datasets); sections 6, 9 and 5 of their cards |
| **B** (section 4) | RC-X2S `--only compare`: the comparisons on PolypGen, with and without C4, and the exploratory metrics per centre | **done** (2026-12-25, at `d1f68a7`; RC-X2S section 6) |

They stay apart because PolypGen's outcomes belong to the two authors only, and because B waits for nothing.
**The order of A and B does not matter.** Each rebuilds the summaries from its own rows only, so after both are
committed the summaries are rebuilt once more from the repository.

**Blinding:** both write test rows. Send the zips and the `===== SUMMARY =====` block, never the full log, and do not
open the tables before the research lead says so.

**Both are done, so sections 1 to 3 are the record of what was needed (2026-12-27).** The two X3c datasets and
`alexbd79/ex1-passes-acc3-b2b` (8 files from `alexbd79/notebook0c08deaf28/6`, private, shared with both authors) now
exist, and A2 read them.

## 1. What RC-C1 still needs

RC-C1 reads per-probe outcomes, which are never in git. It stops before computing anything if one of its 28 arms
lacks its seed-0 test outcomes. The committed results of all 28 arms are there.

**Nothing is missing any more (2026-12-25).** The last three datasets (four arms) were recovered with cell X3d of
`SESSIONS_2026-12-06_seed0_completion.md`, which records their versions and checks (every compared row equal, largest
difference 0):

| Arm | Dataset | Shared with Soheil's account |
|---|---|---|
| E5 magnitude and activation, B2 | `soheiljafarifard/e5-mag-act-b2-test-outcomes` | Soheil's own |
| E5 Taylor, B2 | `alexbd79/e5-tay-b2-test-outcomes` | yes |
| E6, B2 | `alexbd79/e6-b2-test-outcomes` | yes |

**Recorded, but not confirmed as readable from Soheil's account** (section 2 checks them): `e3-seed0-handoff` and
`e3-seed0-awq`; the grid's `e5-mag-b1-seed0`, `e5-mag-b3-seed0`, `e5-tay-b1-seed0`, `e6-b1-seed0`,
`e5-act-b1-seed0`, `e5-act-b3-seed0`, `e5-tay-b3-seed0`, `e6-b3-seed0`; `a1-b2-seed0`; and account 3's
`e7-b2-seed2` and `e5-mag-b2-seed2`, which the three-seed rows need. An arm with exactly two seeds stops the step.

**Notebook A still waits for two datasets that RC-C1 does not read** (research lead, 2026-12-25: it runs once, with E5R and
E7U in RC-FU1 and RC-EX1). Amir makes them with cell X3c, and shares them with Soheil's account:

| Dataset | From |
|---|---|
| `stamir/e7u-b2-test-outcomes` | `stamir/mip-code9/1` (2026-11-24 15:47) |
| `stamir/e5r-b2-test-outcomes` | a version of Amir's, still being identified |

**A third is missing (2026-12-27): `alexbd79/ex1-passes-acc3-b2b`** was never saved, although the records said so. PC2's save
(`alexbd79/notebook0c08deaf28/6`) and its re-save (`alexbd79/notebook32cf0815c2/1`) both failed without Secrets; it is being
recovered from version 6. RC-EX1 reads it for its native readout: the decoded test answers of E5 magnitude, activation and
Taylor and of E6, all at B2. **The cell of section 3 does not check for it** and would run without it, so attach it before
notebook A starts.

Settled: `alexbd79/ex1-passes-acc3-e4` (E4's decoded answers, for RC-EX1) was made by `alexbd79/notebook757f767fda/1`
(2026-12-19, commit `45bbbe9`); PS3-save is not needed. E7's and E9's check lines are a record only: the cell saves after
its check passes, and both datasets exist.

## 2. The sharing check (first; Soheil's account, CPU, minutes; reads only)

A private notebook, Internet on, the Secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`, no input. The owners of the
grid's datasets and of `a1-b2-seed0` are the scheduled ones, not read from an input path: a `GAP` there can also
mean another owner.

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
python scripts/check_sharing.py alexbd79/e3-seed0-handoff alexbd79/e3-seed0-awq alexbd79/e4-seed0-outcomes alexbd79/e5-mag-b1-seed0 alexbd79/e5-mag-b3-seed0 alexbd79/e5-tay-b1-seed0 alexbd79/e6-b1-seed0 alexbd79/e5-tay-b2-test-outcomes alexbd79/e6-b2-test-outcomes alexbd79/e2-seed2-adapter alexbd79/e7-b2-seed2 alexbd79/e5-mag-b2-seed2 stamir/e5-act-b1-seed0 stamir/e5-act-b3-seed0 stamir/e5-tay-b3-seed0 stamir/e6-b3-seed0 stamir/e7-b2-test-outcomes stamir/e8-b1-seed0 stamir/e8-b2-seed0 stamir/e8-b3-seed0 stamir/e10q-seed0 alexbd79/a1-b2-seed0
```

**Corrected 2026-12-25; run it again.** Soheil's first run (at `bb615eb`) reported 15 gaps in this list and 21 in the
next, many of them false: it asked Kaggle for another account's dataset status, which Kaggle does not give for some datasets
shared to read. `alexbd79/e5-tay-b2-test-outcomes` and `stamir/e7-b2-test-outcomes`, both called `GAP`, appear in Soheil's Add
Input search and can be attached. The check now lists the dataset's files instead. The cell itself is unchanged.

**Pass:** the last line says `0 gaps, 0 not read`. For a `GAP`, the owner adds `soheiljafarifard` on the Sharing tab. These are
model outcomes, nothing of PolypGen.

**The same for what only RC-FU1 and RC-EX1 read** (neither stops without one: the gap shows as "not computed" or as a
missing run). In place of the last line of the cell:

```bash
python scripts/check_sharing.py alexbd79/fbrf-e5-magnitude-seed0 alexbd79/fbrf-e5r-seed0 stamir/fbrf-e5-taylor-seed0 stamir/fbrf-e6-seed0 stamir/fbrf-e7-seed0 stamir/fbrf-e7u-seed0 alexbd79/fbr-registered-val-outcomes alexbd79/fbr-probe-answers-acc3 alexbd79/ex1-passes-acc3-b2a alexbd79/ex1-passes-acc3-b2b alexbd79/ex1-passes-acc3-e3 alexbd79/ex1-passes-acc3-e4 stamir/ex1-passes-amir-teacher stamir/ex1-passes-amir-e8 stamir/ex1-passes-amir-e10q stamir/ex1-passes-e8-b1 stamir/ex1-passes-e8-b3 stamir/e9-seed0-outcomes stamir/a3-b2-seed0 stamir/a4-n256-b2-seed0 stamir/a6-layers-b2-seed0 alexbd79/a4-n32-b2-seed0 alexbd79/a5-logprob-b2-seed0 alexbd79/a6-heads-b2-seed0
```

`alexbd79/ex1-passes-acc3-b2b` is a real `GAP` until it has been recovered (2026-12-27). The A3 to A6 owners are the
scheduled ones. When X3c has run, check `stamir/e5r-b2-test-outcomes` and
`stamir/e7u-b2-test-outcomes` the same way.

## 3. Notebook A: RC-C1, RC-FU1 and RC-EX1

**Attach** (Add Input; every dataset is private; 65 in all, by owner):

RC-C1 (32, the shared data included; RC-FU1 and RC-EX1 read many of them too):

- `soheiljafarifard/`: `medcompress-data`, `r1-e0-test-outcomes`, `r1-e1-e2-test-outcomes`,
  `e5-mag-act-b2-test-outcomes`, `e7-b1-seed0`, `e7-b3-seed0`, `e10-seed0-outcomes`, `e2-seed1-adapter`,
  `e5-mag-b2-seed1`, `e7-b2-seed1`.
- `alexbd79/`: `e3-seed0-handoff`, `e3-seed0-awq`, `e4-seed0-outcomes`, `e5-mag-b1-seed0`, `e5-mag-b3-seed0`,
  `e5-tay-b1-seed0`, `e5-tay-b2-test-outcomes`, `e6-b1-seed0`, `e6-b2-test-outcomes`, `a1-b2-seed0`,
  `e2-seed2-adapter`, `e5-mag-b2-seed2`, `e7-b2-seed2`.
- `stamir/`: `e5-act-b1-seed0`, `e5-act-b3-seed0`, `e5-tay-b3-seed0`, `e6-b3-seed0`, `e7-b2-test-outcomes`,
  `e8-b1-seed0`, `e8-b2-seed0`, `e8-b3-seed0`, `e10q-seed0`.

RC-FU1 and RC-EX1 (33 more):

- `soheiljafarifard/`: `ex1-passes-soheil-a`, `ex1-passes-soheil-e10`, `fbrf-e2-seed0`, `fbrf-e5-activation-seed0`,
  `a2-b2-seed0`, `a4-n64-b2-seed0`, `a5-kl-b2-seed0`.
- `alexbd79/`: `ex1-passes-acc3-b2a`, `ex1-passes-acc3-b2b`, `ex1-passes-acc3-e3`, `ex1-passes-acc3-e4`,
  `fbr-registered-val-outcomes`, `fbr-probe-answers-acc3`, `fbrf-e5-magnitude-seed0`, `fbrf-e5r-seed0`,
  `a4-n32-b2-seed0`, `a5-logprob-b2-seed0`, `a6-heads-b2-seed0`.
- `stamir/`: `e5r-b2-test-outcomes`, `e7u-b2-test-outcomes`, `e9-seed0-outcomes`, `ex1-passes-amir-teacher`,
  `ex1-passes-amir-e8`, `ex1-passes-amir-e10q`, `ex1-passes-e8-b1`, `ex1-passes-e8-b3`, `fbrf-e5-taylor-seed0`,
  `fbrf-e6-seed0`, `fbrf-e7-seed0`, `fbrf-e7u-seed0`, `a3-b2-seed0`, `a4-n256-b2-seed0`, `a6-layers-b2-seed0`.
  **The first two do not exist yet** (cell X3c; section 1).

**`alexbd79/ex1-passes-acc3-b2b` does not exist yet either** (2026-12-27; section 1).

The owners of the B1 and B3 grid's and the A1 to A6 datasets are the scheduled ones.
**Not:** `e5-act-b3-seed0-pruned` (the rerun: a second, different copy of one run stops RC-C1) and any `x2s-*` or
`polypgen-*` dataset.

**Time:** about 30 to 60 min, an estimate. RC-C1 allows 30 min and RC-EX1 15 to 30 min by their cards; RC-FU1 takes
minutes. On a laptop, with made-up
outcomes of the real sizes: RC-C1's three steps 1.3 min, RC-EX1 5.3 min for 30 runs.

**What the cell does.** It first checks that RC-C1's 34 runs and E5R's and E7U's test outcomes are attached; if one is
missing it names it and starts nothing, because this notebook runs once. Then each analysis gets its own copy of the repository and its own output folder, so none reads what
another wrote, and one that stops does not stop the next. RC-C1 gets only the hand-offs with its 34 runs' test
outcomes (28 arms at seed 0, six runs of seeds 1 and 2), chosen by run path (`scripts/analysis_inputs.py`):
the card runner links every outcomes hand-off it is given and refuses two of one run, so a recovered dataset beside the
original would stop it, even with the same bytes. The cell asks for the six seed runs as well: without them stage 09 leaves the three-seed rows out and still ends `ok`. RC-EX1 reads
every attached run at seed 0. **Seeds 1 and 2 are kept out of it (confirmed by the research lead, 2026-12-25):** its card's list
(section 3d) names no seed dataset, and its audit drops the union of all attached arms' non-finite images, so the seeds,
attached here for RC-C1, would change the seed-0 rows. The check of the training answers' patterns (card section 3d) is not repeated: it
passed on 2026-12-08 and is committed.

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
RUN="c1 fu1 ex1"                                                 # the analyses to run, in this order
for WHICH in comparisons exploratory; do                         # everything is attached, or nothing starts
  python scripts/analysis_inputs.py "$WHICH" > /dev/null || { echo "STOP: $WHICH: an input is missing (above); nothing ran; attach it and rerun the cell"; exit 1; }
done
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
row() {         # NAME: its own copy of the clone and its own output folder
  R=/kaggle/working/rows/$1; W=/kaggle/temp/rows/$1; rm -rf "$R" "$W"; mkdir -p "$R" "$W"
  cp -r /kaggle/working/medvlm-compression-audit "$W/repo"; cd "$W/repo"
}
card() {        # WHICH (comparisons or external), then run_card.py's arguments
  local WHICH=$1 FOLDERS FROM="" F CODE; shift
  FOLDERS=$(python scripts/analysis_inputs.py "$WHICH" 2> "$R/inputs.txt"); CODE=$?
  cat "$R/inputs.txt" | tee -a "$SUMMARY"
  [ "$CODE" = 0 ] || { note "$WHICH: not run, an input is missing (above)"; return; }
  while read -r F; do FROM="$FROM --from $F"; done <<< "$FOLDERS"
  python scripts/run_card.py "$@" --out "$R" $FROM > "$R/log.txt" 2>&1; CODE=$?     # the log stays on Kaggle
  note "$WHICH: exit $CODE"
  grep -E "^- Outcome:" "$R/log.txt" | tail -1 | tee -a "$SUMMARY"
  for F in "$R"/results_*.zip; do [ -f "$F" ] && cp "$F" /kaggle/working/; done
}
for A in $RUN; do
  row "$A"
  case "$A" in
    c1)  card comparisons --card RC-C1 ;;
    fu1) python scripts/fbr_followup_analysis.py --outcomes /kaggle/input > "$R/log.txt" 2>&1; CODE=$?
         note "fu1: exit $CODE"; grep -E "^[0-9]+ comparison rows|^STOP" "$R/log.txt" | tee -a "$SUMMARY"
         [ "$CODE" = 0 ] && zip -q -r /kaggle/working/followup_analysis.zip results/exploratory/fbr_followup_analysis ;;
    ex1) ROOTS=$(python scripts/analysis_inputs.py exploratory 2> "$R/inputs.txt"); CODE=$?
         cat "$R/inputs.txt" | tee -a "$SUMMARY"
         [ "$CODE" = 0 ] || { note "ex1: not run, no outcomes attached"; continue; }
         ARGS=""; while read -r F; do ARGS="$ARGS --outcomes $F"; done <<< "$ROOTS"
         python scripts/exploratory_analysis.py $ARGS > "$R/log.txt" 2>&1; CODE=$?
         note "ex1: exit $CODE"; grep -E "^[a-z_]+[.]csv: [0-9]+ rows" "$R/log.txt" | tee -a "$SUMMARY"
         [ "$CODE" = 0 ] && zip -q -r /kaggle/working/exploratory.zip results/exploratory ;;
  esac
done

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Pass lines:** `comparisons: 34 of 34 runs found`; `comparisons: exit 0` and `- Outcome: all steps ok`; `fu1: exit 0`; `ex1: exit 0`.
A `MISSING` line names the run and the dataset to attach; nothing ran then.
**Send:** the results zip of RC-C1, `followup_analysis.zip`, `exploratory.zip` and the summary.

**Commit** (unchanged, SHA-256 and row counts only): RC-C1's `results/comparisons/` and `results/comparisons_unfiltered/`;
`results/exploratory/fbr_followup_analysis/`; RC-EX1's files (its card, section 4). The summaries, tables and
`VERDICTS.md` are rebuilt in the repository from all committed rows.

## 4. Notebook B: the comparisons on PolypGen (RC-X2S, `--only compare`)

**Attach:** `medcompress-data` and the 28 `x2s-*` datasets: Soheil's 14 and Amir's 14 (RC-X2S section 6 names them; each
run printed `SHARE OK`). No image, no frozen set, no model:

- `soheiljafarifard/`: `x2s-e1-s0`, `x2s-e10-s0`, `x2s-e2-s0`, `x2s-e2-s1`, `x2s-e4-s0`, `x2s-e5-activation-b2-s0`, `x2s-e5-activation-b3-s0`, `x2s-e5-magnitude-b2-s0`, `x2s-e5-magnitude-b2-s1`, `x2s-e7-b1-s0`, `x2s-e7-b2-s0`, `x2s-e7-b2-s1`, `x2s-e7-b3-s0`, `x2s-e7u-b2-s0`.
- `stamir/`: `x2s-e0-s0`, `x2s-e10q-s0`, `x2s-e2-s2`, `x2s-e3-awq-w4-s0`, `x2s-e3-w4-s0`, `x2s-e3-w8-s0`, `x2s-e3-w8a8-s0`, `x2s-e5-magnitude-b2-s2`, `x2s-e5-taylor-b2-s0`, `x2s-e5r-b2-s0`, `x2s-e6-b2-s0`, `x2s-e7-b2-s2`, `x2s-e8-b2-s0`, `x2s-e9-s0`.

**Metrics per centre** (exploratory, not pre-registered; pre-registration, section 10, note of 2026-12-25): the same
session computes them from the attached per-image outcomes (`scripts/polypgen_centres.py`), after the comparisons
and their tables, and then fills the two tables per centre. The step stops if a model's outcomes do not give its
committed rows of the whole set; the comparisons are then in the zip all the same, and the `Outcome` line names the
step (it says "setting open", the runner's word for exit code 4; the log gives the reason).

**Time:** about 15 min with the set-up, an estimate (2 min for the five steps on a laptop, with made-up outcomes of
the frozen set's size).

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
row() {         # NAME: its own copy of the clone and its own output folder
  R=/kaggle/working/rows/$1; W=/kaggle/temp/rows/$1; rm -rf "$R" "$W"; mkdir -p "$R" "$W"
  cp -r /kaggle/working/medvlm-compression-audit "$W/repo"; cd "$W/repo"
}
card() {        # WHICH (comparisons or external), then run_card.py's arguments
  local WHICH=$1 FOLDERS FROM="" F CODE; shift
  FOLDERS=$(python scripts/analysis_inputs.py "$WHICH" 2> "$R/inputs.txt"); CODE=$?
  cat "$R/inputs.txt" | tee -a "$SUMMARY"
  [ "$CODE" = 0 ] || { note "$WHICH: not run, an input is missing (above)"; return; }
  while read -r F; do FROM="$FROM --from $F"; done <<< "$FOLDERS"
  python scripts/run_card.py "$@" --out "$R" $FROM > "$R/log.txt" 2>&1; CODE=$?     # the log stays on Kaggle
  note "$WHICH: exit $CODE"
  grep -E "^- Outcome:" "$R/log.txt" | tail -1 | tee -a "$SUMMARY"
  for F in "$R"/results_*.zip; do [ -f "$F" ] && cp "$F" /kaggle/working/; done
}
row x2s
card external --card RC-X2S --only compare

echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Pass lines:** `external: 28 of 28 runs found`; `external: exit 0` and `- Outcome: all steps ok`. **Send:** the results zip and the
summary. **Commit** (unchanged): `results/comparisons_external/`, `results/comparisons_external_noC4/` and
`results/exploratory/polypgen_centres/`; then the summaries are rebuilt, which fills the appendix tables of the
comparisons without C4 and of the metrics per centre.

## 5. What only Kaggle shows

That the real outcomes load and agree with one another. Here both cells ran on made-up outcomes, with every run at its
real path and the tests' real numbers of probes:

- **Notebook B** ran to the end. The per-centre step's check against the committed rows passed because rows that fit the
  made-up outcomes were put in the copy used here; with one of them changed, that step stopped, and the zip still held
  both folders of comparisons. Only Kaggle shows that the real outcomes give the real rows.
- **Notebook A:** RC-C1 and RC-EX1 ran to the end. RC-FU1 stopped with exit 5, as it must on made-up outcomes: they do not
  reproduce the committed rows. So its intervals did not run in this cell (its own tests cover them). Decoded answers were
  not made up, so RC-EX1's native readout was empty. With E7U's dataset left out, the cell named it and started nothing.
- **The sharing check** was tested with a stand-in client only: whether Kaggle lists a dataset's files to an account that
  may only read it is seen in Soheil's next run. A `GAP` line now ends with Kaggle's own answer.

The real times, and who can read what (section 2), are Kaggle's to show.
