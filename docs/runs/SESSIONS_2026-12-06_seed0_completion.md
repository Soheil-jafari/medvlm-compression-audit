# Seed 0: every run still needed before RC-C1 and RC-EX1 can run completely (2026-12-06)

**Corrected 2026-12-07 (research lead):** P7, P10 (account 3, 2026-12-05) and FBR cells (v-a)
(Soheil, 2026-12-05) and (v-b) (the gate, passed) have run and are off the plan; E8 B1 and B3
decode their test answers in the same session, after PS2's summary; E4's estimate corrected
(T1 paused at update 113 of 625); the FBR follow-up added as section 5 (exploratory).

**Schedule of 2026-12-07 (research lead):** E8 B1 and B3 (with decoding) go to Amir, after PS2's
summary (Soheil shares `e7-b1-seed0` and `e7-b3-seed0` with him); Soheil shares
`fbr-e2-margins-v2` with Amir and `alexbd79` (account 3); F1 runs on account 3 now (CPU),
alongside cell (3g); Soheil's order: PS2 alongside E4 T2, then F0, then T3; E4 runs with
`MEDCOMPRESS_STOP_AFTER_HOURS=9.5` from T3 on (T3 saves `e4-seed0-s3`; the final session
follows).

**2026-12-08 (research lead):** E4 T2 failed before training (a resume hand-off attached twice;
fixed, RC-E4 card) and reruns as the long session (`MEDCOMPRESS_STOP_AFTER_HOURS=9.5`, attach
only `e4-seed0-s1`, `SLUG=e4-seed0-s2`), then a final session. X1b's check passed; its save
waits for a rerun with the Secrets on. Cell (3g) ran and is committed
(`results/exploratory/native_readout_val/`; RC-EX1 card).

**2026-12-08 (research lead), b:** Amir runs his five rows as two chained notebooks at the same
time (section 6: notebook A, E8-B1 then E8-B3; notebook B, PA1, PA2, PA3). Plan corrections:
`g2-b2-seed0-pruned-s2b` does not exist (`-s2` holds both E5 Taylor and E6); the owners of the B2
pruned datasets are recorded from the input paths in the logs; `e5r-b2-test-outcomes` was never
seen in a log, so PC1 runs without it (section 1, "E5R's test outcomes"); `e7-b1-seed0` did not
exist (G9 ran as version 27 of a notebook later reused for E4 T1): Soheil rebuilds it before
notebook A and PS1.

Follows `SESSIONS_2026-11-24_seed0_phase_b.md` (its cell, section 2, is the one the card runs
below use). **Every hour here is an estimate**, from the measured passes named in each row. The
weekly quota is about 30 T4 hours per account and a session stops at 12 h; every row here is
under 6 h. A T4 x2 session counts once against the quota.

## 1. What each final step still lacks

**2026-12-27 (research lead): `alexbd79/ex1-passes-acc3-b2b` was never saved.** PC2 ran (every pass exit 0), but its save
(`alexbd79/notebook0c08deaf28/6`) and the re-save on CPU (`alexbd79/notebook32cf0815c2/1`) both failed without Secrets; the
"re-saved on CPU" of the earlier records was wrong. It is being recovered from version 6. RC-EX1 reads it: the decoded test
answers of E5 magnitude, activation and Taylor and of E6, all at B2. **Recovered the same day** (research lead): 8 files from
version 6, private, shared with both authors; RC-EX1 has read it.

**2026-12-25:** the three X3d recoveries that RC-C1 waited for exist (E5 magnitude and activation, E5 Taylor, E6 at B2;
cell X3d's table), so **RC-C1 lacks nothing that is not saved**. X3c (E5R, E7U; RC-FU1 and RC-EX1) is still to come from
Amir. **PS3 is settled and cell PS3-save is not needed:** `alexbd79/ex1-passes-acc3-e4` was made by
`alexbd79/notebook757f767fda/1` (2026-12-19, commit `45bbbe9`; `DATASET OK`, shared with both authors); the run of
2026-12-23 (`alexbd79/notebookbc2fa74275/1`, commit `27fe828`) was a repeat whose save was refused.

**2026-12-18:** E4 is evaluated (account 3, RC-E4 section 7, at `97499b4`; all steps ok; the zip
committed unchanged, RC-E4 section 6): **`alexbd79/e4-seed0-outcomes`** (4 files; shared with
soheiljafarifard and stamir) is the E4 dataset RC-C1 and RC-EX1 read. PS3 runs next on account 3
(row PS3, section 3; it saves `ex1-passes-acc3-e4`). Amir's X3d made **`stamir/e7-b2-test-outcomes`**
and **`stamir/e9-seed0-outcomes`** (the cell saves only after `check_outcomes.py` passes);
their printed check lines are pending (cell X3d's table).

**2026-12-17:** E4's final session trained all 625 updates and saved its model, then failed at
`import gptqmodel` (an unpinned `tokenicer`; pinned now). Its evaluation runs alone from
`e4-seed0-quantized` (RC-E4 card, section 7) and saves `e4-seed0-outcomes`, which RC-C1 and
RC-EX1 read in place of "the last `e4-seed0-s<n>`". F8 moves to Amir.

**2026-12-17:** round 2 of the amendment is committed; RC-C1's card (section 2a) lists what it still
lacks. The outcomes that may be gone (E9's, E7's and the other B2 arms') have a recovery cell, X3d
below. E8 at B1 and B3: both results zips are committed byte for byte (`193ac520...` and
`0edc13e2...`, 2026-12-09). F8's rerun reported `DATASET OK stamir/fbrf-e6-seed0`; its results zip has
not arrived (the file sent was E7's older one, `8d085a96...`). 2026-12-18: F8's zip and rebuild check
are committed (section 7); F4-F9 are all done. Notebook A's summary and E7U's rebuild check are
committed too (section 7): F1 and F4-F9 are fully recorded. The follow-up's analysis is card RC-FU1
(CPU, from the committed rows; ready, not run). E9's outcome files are in the older format: X3d's
E9 branch passes on them (cell X3d).

**2026-12-15:** the follow-up's F4, F5, F9 (notebook A) and F6, F7 (notebook C) are committed;
F8 (E6) crashed at its save after training (fixed) and runs again alone (section 7). Neither
RC-C1 nor RC-EX1 reads the follow-up. The rest of this block is unchanged since 2026-12-11.

**As of 2026-12-11** (the text after this block is the record of 2026-12-06 to 2026-12-08).
Apart from E4 (its final session, then PS3), the follow-up's notebooks A and C (F4-F9, read by
neither step) and X3c (E5R's and E7U's test outcomes), RC-C1 and RC-EX1 lack:

- **Both: the B2 test outcomes of E5 magnitude and activation (Soheil), E5 Taylor and E6
  (account 3) and E7 (Amir).** Their datasets' names are not recorded, and no owner has
  confirmed they still exist. RC-C1 stops without them (5 of its 28 arms; exit 5 names each);
  RC-EX1 lists them as missing. If one is gone: that arm's two test passes again from its pruned
  dataset (`06_evaluate.py ... -o evaluation.split=test` and `test_unfiltered`), about 1.4 h per
  arm (32 + 50 min measured).
- **RC-EX1: E9's outcomes, all three splits.** They are in RC-E9's outputs dataset (Amir); its
  name is not recorded and no one has confirmed it still exists. PA1's 14 rows per split were
  compared with the committed results, which does not need that dataset. `ex1-passes-amir-teacher`
  (7 files) holds E9's audit margins and the decoded answers, not its outcomes. If the dataset is
  gone: PA1's three E9 lines again without `--audit-only` (about 3 h; section 2).
- **Both: sharing with the account that runs them** (Soheil's, by section 2). Recorded as shared
  with all three accounts: Amir's E8 and E10Q datasets and every passes dataset of PA1-PA3, PC1-PC3
  and notebook A. Not recorded (owners as scheduled, not as recorded): `e3-seed0-handoff`,
  `e3-seed0-awq`; the grid's `e5-mag-b1-seed0`, `e5-mag-b3-seed0`, `e5-tay-b1-seed0`,
  `e6-b1-seed0` (scheduled on account 3) and `e5-act-b1-seed0`, `e5-act-b3-seed0`,
  `e5-tay-b3-seed0`, `e6-b3-seed0` (scheduled on Amir's); the B2 test outcomes of the first
  bullet; RC-E9's outputs dataset; `a1-b2-seed0`, the A2-A6 datasets (RC-EX1) and
  `fbr-registered-val-outcomes`. An unshared dataset shows only as a
  missing arm (RC-C1) or a missing run (RC-EX1's `SUMMARY.md`), so each Sharing tab is checked
  before the CPU runs.

Everything else is in a named dataset: validation outcomes of E1 and E2 (PS1), E10 (PS2), E5
Taylor, E6, E7U and E5R at B2 (PC1), E5 magnitude, E5 activation and E7 at B2
(`fbr-registered-val-outcomes`), E0 (`r1-e0-test-outcomes`), E8 at B1, B2 and B3 (their
outcomes hand-offs, 3 files each by the run reports); the audit margins of E3 `w4`, `w8`, `w8a8`
(PC3) and E9 (PA1); decoded test answers (PS1, PS2, PA1-PA3, PC1-PC3, each pass exit 0) of every
saved model except E4 and E8 at B1 and B3, whose passes datasets of notebook A are saved
(`stamir/ex1-passes-e8-b1`, `-b3`) but whose decoding lines were not quoted.

**RC-C1** (Soheil, CPU; stops before computing anything if any of its 28 arms lacks seed-0 test
outcomes, card section 2a): E10's hand-off (X1b), E8 at B1 and B3, E4. Everything else is
saved: E10Q is `e10q-seed0` (Z1, Amir; holds `E10Q_seed0_quantized` and `E10Q_seed0_outcomes`,
shared with Soheil and account 3 by the run), A1 is `a1-b2-seed0`, the B1 / B3 grid and E8 B2
are saved.

**RC-EX1** (CPU; reads whatever is attached and lists what is missing):

- validation outcomes not in any known dataset (the old notebook outputs are not searched, as the
  research lead decided for FBR on 2026-12-03): E5 Taylor, E6, E7U and E5R at B2 (PC1 makes
  them; `e5r-b2-test-outcomes` was never seen in a log, 2026-12-08); E1 and E2; E10. E0's is in `r1-e0-test-outcomes`; E5 magnitude, E5
  activation and E7 at B2 are in `fbr-registered-val-outcomes` (cell (v-a), 2026-12-05); E3, E9,
  E10Q, E8 B2, the B1 / B3 grid and the A-series saved theirs;
- the mask audit's margins of the runs evaluated before 2026-11-20: E3 `w4`, `w8`, `w8a8` and
  E9, all three splits (audit-only reruns). The B2 arms' new validation passes save theirs;
- decoded probe answers on the test splits (section 3e): only for arms whose model was saved,
  table below;
- the phase-B arms still to run: E8 B1 and B3, E4 (P7 and P10 ran on 2026-12-05, committed
  2026-12-07).

**Decoded test answers: which models exist.** `fbr_probe_answers.py` loads the run's model as
stage 06 does, so it needs the saved model (a pruned arm also replays the committed
`removal.json` on the saved pruned weights).

| Model saved (section 3e can run) | Model not saved (section 3e cannot run without repeating the run) |
|---|---|
| E0 (`e0-teacher-adapter`), E1 (`1-seed0-adapter`; its title is `e1-seed0-adapter`), E2 (`e2-seed0-adapter`), E10 (`e10-seed0-adapter`) | E5 x 3 and E6 at B1 and B3 (their sessions export outcomes only) |
| E3 `w4`, `w8`, `w8a8` (`e3-seed0-handoff`), E3 `awq_w4` (`e3-seed0-awq`), E9 (`e9-seed0-quantized`) | A1-A6 (outcomes only; the cards write no model hand-off; P7 and P10 ran without decoding, so their option is gone, research lead 2026-12-07) |
| E5 x 3, E6, E7, E5R, E7U at B2 (`g2-b2-seed0-pruned-s1a`, `-s1b`, `-s2` (E5 Taylor and E6), `-s4`, `-s5`, `-s5b`) | E8 at B1 and B3 (RC-E8 exports the quantized model of B2 only) |
| E7 at B1 and B3 (`e7-b1-seed0`, `e7-b3-seed0`), E8 at B2 (`e8-b2-seed0`), E10Q (`e10q-seed0`), E4 (its last session's dataset) | |

RC-EX1 section 3e's list of 18 runs included E5 activation at B1; its model was not saved.

**E5R's test outcomes (2026-12-08).** RC-EX1 reads E5R's two test outcome files from
`e5r-b2-test-outcomes` (its card, section 3c and the input table), the dataset section 3c was to
save from `/kaggle/working/outputs/`. Section 3c ran (E5R's `metrics_test.csv` and
`metrics_test_unfiltered.csv` were committed on 2026-11-25), but no log shows the dataset, so it
was probably never saved, and E5R's test outcomes are then in no recorded dataset. What is
needed, one of: (a) the output of the notebook version that ran section 3c, if it still exists,
saved as `e5r-b2-test-outcomes` (`kaggle kernels output <owner>/<notebook>/<version>
--file-pattern "^outputs/E5R/" --page-size 200`, then `save_dataset.py`); or (b) E5R's two test
passes again from `g2-b2-seed0-pruned-s5` (`06_evaluate.py --exp E5R --budget B2` with
`-o evaluation.split=test` and `test_unfiltered`, about 1.4 h: 32 and 50 min measured), checked
against the committed files as X1b checked E10's (`check_outcomes.py`). **Decided (research
lead, 2026-12-08): (a), with (b) only if the section 3c notebook version cannot be found**: cell
X3c below, rows X3c-E5R and X3c-E7U. `e7u-b2-test-outcomes`, saved by the same section, is not checked either; its owner
looks for it the same way. E5R's validation file: PC1 makes it (its validation pass runs, since
nothing of E5R's is attached).

**Cell X3c: E5R's (or E7U's) test outcomes re-packed from the section 3c notebook version (CPU;
2026-12-08).** Same provenance as X1b: the original run's own files, checked against the
committed rows, no GPU. The cell downloads only the files under `outputs/<EXP>/B2/seed0/` of that
notebook version (`kaggle kernels output`, with the notebook's Kaggle Secrets), recomputes the
probe-suite rows of both test files and compares them with the committed `metrics_test.csv` and
`metrics_test_unfiltered.csv` (`check_outcomes.py`: the number of rows compared and the largest
difference only, never a metric; it stops above 1e-9), then exports and verifies the outcomes
hand-off `<EXP>_seed0_B2_outcomes` and saves it as `e5r-b2-test-outcomes` (or
`e7u-b2-test-outcomes`). It keeps the test files only (`outcomes_test*.npz`, and `audit_test*.npz`
if present): PC1 makes E5R's validation file, and two different copies of one run's file stop
RC-EX1's analysis.

- **Which account.** No record names the account that ran section 3c: the card says "any
  account", the results came without a run report (the cells did not use `run_card.py`), and the
  results files record no account. Where to look first (an inference from the inputs, not a
  record): E5R's cell needed `g2-b2-seed0-pruned-s5` (alexbd79's), E7U's `-s5b`
  (soheiljafarifard's); RC-R1 part 1, committed with them, ran on soheiljafarifard's datasets.
  The 3c log names the version only if it was kept. Run the cell on the account that owns the
  notebook (`kaggle kernels output` reads only notebooks this login can open); the dataset then
  belongs to that account, so share it with whoever runs RC-EX1 (`MEDCOMPRESS_SHARE_WITH` or the
  Sharing tab).
- **Two lines** change between E5R and E7U: `SRC=` (that version) and `EXP=`.
- **How it ends.** `STOP: need exactly one outcomes_test.npz ... found: none`: the version did not
  keep the files (or the version number is not taken by the client and another version came):
  try another version, else option (b). A `check_outcomes.py` stop is a finding for the research
  lead, not a switch to (b) (the evaluation code these rows use is unchanged since the 3c
  results were committed, 2026-11-25). `DATASET ERROR ... already exists`: the dataset was saved
  after all, on that account; send that line. Not tested here: the client's handling of the
  version in `SRC` and of `--file-pattern` (the cell stops if `--file-pattern` is missing and
  passes `--page-size` only if offered); the rest ran in a dry run with a fake client and the
  check and export ran on synthetic E5R and E7U files (`tests/test_compared_arms.py`).

Any account that can open the notebook; no GPU; Internet on; Secrets attached; no input needed.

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
SRC=OWNER/NOTEBOOK/VERSION        # the notebook version that ran section 3c (i) for E5R, or (ii) for E7U
EXP=E5R                           # E5R, or E7U
NAME=$(echo "$EXP" | tr 'A-Z' 'a-z')-b2-test-outcomes
DL=/kaggle/working/download_$EXP; rm -rf "$DL"; mkdir -p "$DL"
python - "$SRC" "$DL" ".*outputs/$EXP/B2/seed0/" <<'PY' || exit 1
import subprocess, sys
sys.path.insert(0, "src")
from medcompress.utils.kaggle_dataset import DatasetError, load_credentials
src, out, pattern = sys.argv[1:4]
try:
    load_credentials()   # the Kaggle Secrets, into this process only; never printed
except DatasetError as exc:
    sys.exit(f"STOP: {exc}")
help = subprocess.run(["kaggle", "kernels", "output", "-h"], capture_output=True, text=True)
usage = help.stdout + help.stderr
if "--file-pattern" not in usage:
    sys.exit("STOP: this Kaggle client has no --file-pattern for 'kernels output'; nothing downloaded")
cmd = ["kaggle", "kernels", "output", src, "-p", out, "--file-pattern", pattern]
cmd += ["--page-size", "200"] if "--page-size" in usage else []
code = subprocess.call(cmd)
if code:
    sys.exit(f"STOP: kaggle kernels output exited {code} (is {src} this account's, with that version?)")
PY
FOUND=$(find "$DL" -name outcomes_test.npz)
[ "$(echo "$FOUND" | grep -c .)" = 1 ] || { echo "STOP: need exactly one outcomes_test.npz from $SRC under outputs/$EXP/B2/seed0; found: ${FOUND:-none} (none: the version did not keep it; use option (b))"; exit 1; }
RUN_DIR=$(dirname "$FOUND")
[ -f "$RUN_DIR/outcomes_test_unfiltered.npz" ] || { echo "STOP: outcomes_test_unfiltered.npz is missing in $RUN_DIR"; exit 1; }
ls -l "$RUN_DIR"                                                 # names and sizes only
RUN=$MEDCOMPRESS_OUTPUT_ROOT/$EXP/B2/seed0; rm -rf "$RUN"; mkdir -p "$RUN"
for F in outcomes_test.npz outcomes_test_unfiltered.npz audit_test.npz audit_test_unfiltered.npz; do
  [ -f "$RUN_DIR/$F" ] && cp "$RUN_DIR/$F" "$RUN/"   # the test files only: PC1 makes E5R's validation file
done
python scripts/check_outcomes.py --exp "$EXP" --budget B2 --seed 0 || exit 1   # counts and the largest difference only
OUT=/kaggle/working/handoff/${EXP}_seed0_B2_outcomes; rm -rf /kaggle/working/handoff
python scripts/handoff.py export --kind outcomes --exp "$EXP" --budget B2 --seed 0 --out "$OUT" || exit 1
python scripts/handoff.py verify "$OUT" --kind outcomes || exit 1
python scripts/save_dataset.py --name "$NAME" --src /kaggle/working/handoff
```

Send back the `ls -l` lines (names and sizes), the two `rows compared` lines, `OK`, the export
line and the `DATASET` line; nothing to commit.

**X3c, checked again 2026-12-17 (against the branch as it stands): both rows are current, no line
changes.** Read in the source of the client the cell installs (2.2.5): a version number in `SRC` is
taken and sent as `v<N>`, `--file-pattern` is a regular expression searched in the file's path, and
every page of files is fetched whatever `--page-size` says. `check_outcomes.py`, `handoff.py` and
`save_dataset.py` take the same arguments as before. What it still needs: the section 3c notebook
version for `SRC`. The same holds for `E7U` and `E5R` alike.

**X3c, 2026-12-25 (research lead): both are Amir's.** `E7U`: `SRC=stamir/mip-code9/1` (2026-11-24 15:47; inputs
`medcompress-data`, `e2-seed0-adapter`, `g2-b2-seed0-pruned-s5b`; 86 min). `E5R`: a version of Amir's, still being
identified; not `alexbd79/notebookac941bf5f4/16` (account 3, 2026-11-23), which is E5R's validation resume, not its test.

**Cell X3d: the other outcomes, recovered from a card's notebook version (CPU; 2026-12-17).** For the
runs whose outcomes dataset is not found. Two cases:

- **E7, E5 (magnitude and activation), E5 Taylor, E6 at B2:** their test sessions wrote an outcomes
  hand-off, named in the run report. The cell downloads that hand-off alone, checks it against its
  own manifest (SHA-256), recomputes the probe-suite rows from it and compares them with the
  committed files (`check_outcomes.py`: counts and the largest difference only), then saves it
  unchanged.
- **E9:** its card exports the quantized model only, so **its outcomes were never a hand-off**: unless
  Amir saved them by hand (RC-E9's card asked for it, no dataset is recorded), they exist only under `outputs/E9/nobudget/seed0/` of the notebook version that ran validation and both
  tests. The cell takes the three files, checks all three splits (`--splits val ...`), then exports
  and saves them. The validation file is kept too: no other dataset is known to hold it.

**E9's files are in the older format (research lead, 2026-12-18; checked here the same day).**
Amir downloaded them by hand from that version (`outcomes.npz`, `outcomes_test.npz`,
`outcomes_test_unfiltered.npz`): 14 arrays, without `audit_original_margin`,
`audit_lesion_margin` and `audit_random_margin` (the evaluation writes them from `2ecf302`,
2026-11-20, on). **The E9 branch passes on such files; nothing changes in the cell.**
`check_outcomes.py` recomputes the probe-suite rows from the `probe_*` arrays only (the margins
feed no row it compares), and `handoff.py export` copies the run folder byte for byte, so the
hand-off keeps the 14 arrays and its manifest lists the three files with their SHA-256 (a manifest
lists files, not the arrays inside). Test: `tests/test_compared_arms.py`,
`test_e9_files_without_the_audit_margins_are_checked_and_exported_unchanged` (exactly the 14 names,
all three splits, check exit 0 with "largest difference 0" three times, export and verify, the
same bytes and arrays in the hand-off). Not testable here: that today's code reproduces the
committed E9 rows from the real files of `74104b4` (only the Kaggle run shows it). E9's margins
are in PA1's audit files (`stamir/ex1-passes-amir-teacher`); how RC-EX1 treats an arm without
them: `docs/decisions/audit_nonfinite_2026-11-25.md`, addendum of 2026-12-18. **Amir runs `E7`
now** (its files are in the current format), then `E9`.

**Which version.** Each run report names the run's start and commit; the right version's log shows the
same two. **Order (research lead, 2026-12-18):** Amir runs `E7` first, then `E9`; the other three
rows only if their owners do not find the dataset.

| `ROW` | Run report | Started (UTC), commit | Owner, notebook, version | Dataset it makes |
|---|---|---|---|---|
| `E7` | RC-E7 seed 0, the B2 tests | 2026-11-22 22:31, `ba77598` | Amir, `stamir/e7-b2` (public), the version of 2026-11-22: `SRC=stamir/e7-b2/<that version's number>` | `e7-b2-test-outcomes`: **made, `stamir/e7-b2-test-outcomes` (2026-12-18); check lines pending** |
| `E9` | RC-E9 (validation, benchmark, both tests; "quantize ... skipped") | 2026-11-15 18:46, `74104b4` | Amir, `stamir/rc-e9`: `SRC=` the version whose log starts 2026-11-15 18:46 with commit `74104b4` (research lead, 2026-12-18; Amir reads its number off the version list; the latest version holds the benchmark files only; version 3 is the benchmark alone, 2026-11-16, `4f54655`) | `e9-seed0-outcomes`: **made, `stamir/e9-seed0-outcomes` (2026-12-18); check lines pending** |
| `E5MA` | `run_report_RC-E5_seed0_test_mag_act.md` | 2026-11-21 00:00, `2ecf302` | Soheil, `soheiljafarifard/notebook581d7bcf98/11` (2026-11-20 23:58, `2ecf302`) | **made 2026-12-25: `soheiljafarifard/e5-mag-act-b2-test-outcomes`** (`DATASET OK`, 5 files). Rows compared, test / unfiltered: magnitude 92 / 92, activation 77 / 77, largest difference 0. The first save was refused (the name existed); saved again with `--new-version`. Not shared (the Secret was off); RC-C1 runs on the same account |
| `E5T` | `run_report_RC-E5_seed0_test_taylor.md` | 2026-11-21 00:14, `ba77598` | account 3, `alexbd79/notebookac941bf5f4/15` (2026-11-21 00:13, `ba77598`) | **made 2026-12-25: `alexbd79/e5-tay-b2-test-outcomes`** (`DATASET OK`, 3 files; shared with soheiljafarifard and stamir). Rows compared 92 / 92, largest difference 0 |
| `E6` | `run_report_RC-E6_seed0_test.md` | 2026-11-21 01:48, `ba77598` | account 3, the same version (E6 ran in the same session) | **made 2026-12-25: `alexbd79/e6-b2-test-outcomes`** (`DATASET OK`, 3 files; shared with both). Rows compared 80 / 80, largest difference 0 |

On the account that owns the notebook; no GPU; Internet on; `KAGGLE_USERNAME`, `KAGGLE_KEY` and
`MEDCOMPRESS_SHARE_WITH` attached; no input. Two lines change: `SRC=` and `ROW=`.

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
SRC=OWNER/NOTEBOOK/VERSION        # the notebook version that ran the row, for example stamir/rc-e9/1
ROW=E7                            # E7, E9, E5MA, E5T or E6
case "$ROW" in
  E7)   BUNDLE=E7_seed0_outcomes; NAME=e7-b2-test-outcomes; RUNS="E7 --budget B2" ;;
  E5MA) BUNDLE=E5_seed0_outcomes; NAME=e5-mag-act-b2-test-outcomes; RUNS="E5 --budget B2 --variant magnitude;E5 --budget B2 --variant activation" ;;
  E5T)  BUNDLE=E5_seed0_outcomes; NAME=e5-tay-b2-test-outcomes; RUNS="E5 --budget B2 --variant taylor" ;;
  E6)   BUNDLE=E6_seed0_outcomes; NAME=e6-b2-test-outcomes; RUNS="E6 --budget B2" ;;
  E9)   BUNDLE=; NAME=e9-seed0-outcomes; RUNS="E9" ;;
  *) echo "STOP: ROW=$ROW is not one of E7, E9, E5MA, E5T, E6"; exit 1 ;;
esac
PATTERN="(^|/)handoff/$BUNDLE/"; [ -n "$BUNDLE" ] || PATTERN="(^|/)E9/nobudget/seed0/outcomes(_test|_test_unfiltered)?[.]npz$"
DL=/kaggle/temp/download_$ROW; SAVE=/kaggle/temp/recovered_$ROW; rm -rf "$DL" "$SAVE"; mkdir -p "$DL" "$SAVE"
python - "$SRC" "$DL" "$PATTERN" <<'PY' || exit 1
import subprocess, sys
sys.path.insert(0, "src")
from medcompress.utils.kaggle_dataset import DatasetError, load_credentials
src, out, pattern = sys.argv[1:4]
try:
    load_credentials()   # the Kaggle Secrets, into this process only; never printed
except DatasetError as exc:
    sys.exit(f"STOP: {exc}")
code = subprocess.call(["kaggle", "kernels", "output", src, "-p", out, "--file-pattern", pattern, "--page-size", "200"])
if code:
    sys.exit(f"STOP: kaggle kernels output exited {code} (is {src} this account's, with that version?)")
PY
if [ -n "$BUNDLE" ]; then
  FOUND=$(find "$DL" -path "*handoff/$BUNDLE/bundle_manifest.json")
else
  FOUND=$(find "$DL" -path "*E9/nobudget/seed0/outcomes_test.npz")
fi
[ "$(echo "$FOUND" | grep -c .)" = 1 ] || { echo "STOP: expected one copy in $SRC, found: ${FOUND:-none} (none: that version did not keep it, or it is another version)"; exit 1; }
if [ -n "$BUNDLE" ]; then
  cp -r "$(dirname "$FOUND")" "$SAVE/$BUNDLE"
  python scripts/handoff.py verify "$SAVE/$BUNDLE" --kind outcomes || exit 1   # its own SHA-256 list
  mkdir -p "$MEDCOMPRESS_OUTPUT_ROOT" && cp -r "$SAVE/$BUNDLE/output_root/." "$MEDCOMPRESS_OUTPUT_ROOT/"
  SPLITS="test test_unfiltered"
else
  mkdir -p "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget/seed0" && cp "$(dirname "$FOUND")"/outcomes*.npz "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget/seed0/"
  SPLITS="val test test_unfiltered"
fi
ls -lR "$SAVE" "$MEDCOMPRESS_OUTPUT_ROOT" | grep npz               # names and sizes only
echo "$RUNS" | tr ';' '\n' | while read -r R; do
  python scripts/check_outcomes.py --exp $R --seed 0 --splits $SPLITS || exit 1   # counts and the largest difference only
done || exit 1
if [ -z "$BUNDLE" ]; then
  python scripts/handoff.py export --kind outcomes --exp E9 --seed 0 --out "$SAVE/E9_seed0_outcomes" || exit 1
  python scripts/handoff.py verify "$SAVE/E9_seed0_outcomes" --kind outcomes || exit 1
fi
python scripts/save_dataset.py --name "$NAME" --src "$SAVE"
```

Send back the printed lines (names, sizes, `rows compared`, `OK`, `DATASET`, `SHARE`); nothing to
commit. A stop of `check_outcomes.py` is a finding for the research lead. Not tested here: the download
itself; the rest ran here on synthetic runs with a stand-in client (E7 and E9).

**Decoding in the same session: yes for E8 B1 and B3 (research lead, 2026-12-07).** E8 B1 / B3
keep no model, but the card leaves it on disk at the end of the session (only an exported model
is moved into `handoff/`; `card_runner.export_handoffs`). Their test answers are decoded there,
about 0.7 h more each, by these lines after the `run_card.py` line of the session cell (shown for
E8 B1; E8 B3: `--budget B3` and `ex1-passes-e8-b3`). E8 runs only after PS2's summary shows that
decoding a test split works on Kaggle. P7 and P10 ran on 2026-12-05 without these lines: their
option is gone (a rerun would repeat the whole compression).

```bash
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
for SPLIT in test test_unfiltered; do
  CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf python scripts/fbr_probe_answers.py --exp E8 --budget B1 \
    --seed 0 --data-root "$DATA" $FROM --any-split -o evaluation.split=$SPLIT 2>&1 | tail -3 | sed -E 's/, [0-9]+ parse failures//'
done
python scripts/save_dataset.py --name ex1-passes-e8-b1 --src /kaggle/working/outputs/fbr
```

E4 is not affected: its last session exports its model (row PS3).

## 2. The runs, by account

Inputs: **D** = `medcompress-data`, **A** = `e2-seed0-adapter`, **C** = `e0-teacher-cache`.
Card runs use the session cell of the 2026-11-24 page (section 2) with the row's `ARGS` and
`SLUG`; the passes (RC-EX1 sections 3b and 3e) use the cell of section 3 below with the row's
lines. Every cell saves its dataset itself (`--save-dataset` or `save_dataset.py`; Kaggle
Secrets attached); if the report or log shows a save error, save the folder by hand.

| # | Account | What | Inputs | Estimate | Save as |
|---|---|---|---|---|---|
| X3c-E5R, X3c-E7U | the account that owns each section 3c notebook version (CPU; research lead, 2026-12-08: option (a)) | E5R's and E7U's test outcomes checked and re-packed from that version's output (cell X3c, section 1); option (b) for a version that cannot be found | none (the version's output is downloaded) | minutes each | `e5r-b2-test-outcomes`, `e7u-b2-test-outcomes` |
| X1b | Soheil (CPU) | E10's test outcomes checked and re-packed (2026-11-24 page, X1b cell); **ran 2026-12-08: check passed, export verified; saved on the rerun with the Secrets on (`DATASET OK soheiljafarifard/e10-seed0-outcomes`)** | `e10-test-outcomes` only | minutes | `e10-seed0-outcomes` |
| T2, final | Soheil, one after another | `--card RC-E4 --seed 0` (2026-11-24 page, "E4, session T2 onwards"), each with `MEDCOMPRESS_STOP_AFTER_HOURS=9.5` (research lead, 2026-12-08: T2's first attempt failed before training, a bug fixed the same day; the stop is not part of the recipe's fingerprint); the final only if T2's report says PAUSED, one more only if the final's does | D, C and only the previous session's dataset (T2: `e4-seed0-s1`; final: `e4-seed0-s2`) | corrected 2026-12-08 (RC-E4 card): about 2 min per update; T2 9.5 h of training (to about update 390), the final session about 7.8 h of training plus about 2 h for the export, validation, benchmark and tests, about 10 h with setup | `e4-seed0-s2` (T2), `e4-seed0-s3` (final); **T2 ran 2026-12-09 at e4d9b3d: resumed from update 113, paused after update 396 (572.5 min), `DATASET OK soheiljafarifard/e4-seed0-s2`; the final session is running** |
| E8-B1 | Amir, after PS2's summary (research lead, 2026-12-07); chained, notebook A (section 6) | `--card RC-E8 --seed 0 --budget B1`, then the decoding lines of section 1 | D, A, `e7-b1-seed0` | about 4.2 h (Q1, E8 at B2, took about 3.5 h; decoding about 0.7 h); **ran 2026-12-08 at e4d9b3d: all steps ok (run 80.4 min, tests 33.6 + 50.7 min); committed 2026-12-09** | `stamir/e8-b1-seed0` (4 files), `stamir/ex1-passes-e8-b1` (both shared with all three accounts) |
| E8-B3 | Amir, after PS2's summary; chained, notebook A | `--card RC-E8 --seed 0 --budget B3`, then the decoding lines (`--budget B3`) | D, A, `e7-b3-seed0` | about 4.2 h; **ran 2026-12-08 at e4d9b3d: all steps ok (run 64.2 min, tests 28.8 + 44.1 min); committed 2026-12-09** | `stamir/e8-b3-seed0` (4 files), `stamir/ex1-passes-e8-b3` (both shared with all three accounts) |
| PS1 | Soheil | passes: validation E1, E2; decoded tests E1, E2, E7 B1, E7 B3 | D, A, `1-seed0-adapter` (title `e1-seed0-adapter`), `e7-b1-seed0`, `e7-b3-seed0` | about 4.0 h (validation about 0.6 h per arm; decoding about 0.25 h filtered + 0.4 h unfiltered per model); **ran 2026-12-09: every pass exit 0; validation E1 and E2 110 rows each, largest difference 0; the four E7 B1 / B3 bundles verified and linked** | `ex1-passes-soheil-a` (DATASET OK, 10 files) |
| PS2 | Soheil (run first: the first decoding of a test split on Kaggle) | passes: validation E10; decoded tests E10 | D, `e10-seed0-adapter` only (a 2B row: never attach a 3B arm's hand-off with it) | about 1.1 h; **ran: `save_outcomes.py` on validation 114 rows, largest difference 0; both test decoding passes exit 0** | `ex1-passes-soheil-e10` (DATASET OK) |
| PS3 | account 3 (research lead, 2026-12-18; was Soheil's), now: E4 is evaluated | passes: decoded tests E4 | D, A, `soheiljafarifard/e4-seed0-quantized` (all three shared with account 3); Secret `MEDCOMPRESS_SHARE_WITH` = `soheiljafarifard,stamir` | about 0.8 h; **log received 2026-12-23: both passes exit 0 (678 probes on the test split, 1,275 on the unfiltered); the save stopped, `alexbd79/ex1-passes-acc3-e4` exists already: 2026-12-25: that dataset is PS3's result, made by `alexbd79/notebook757f767fda/1` (2026-12-19, `45bbbe9`); this run was a repeat, nothing to save** | `ex1-passes-acc3-e4` |
| PA1 | Amir, **T4 x2**; chained, notebook B (section 6) | passes: E9 audit-only (val, test, unfiltered); decoded tests E0, E9 (both on two T4s) | D, `e0-teacher-adapter`, `e9-seed0-quantized`; RC-E9's outputs dataset if Amir still has it (its name is not recorded; with it the audit flips are checked against the saved ones) | about 3.6 h (E9's validation pass took 56 min in full; the teacher's decoding about twice a student's, an estimate); **reported 2026-12-11: every pass exit 0; E9 audit-only on validation, test and unfiltered test, 14 rows compared with the committed results on each, largest difference 0 (this compares with the committed rows, not with the saved outcomes, so it does not show whether RC-E9's outputs dataset was attached; the summary does not say the audit flips equal the saved ones); decoded tests of E0 and E9 written (678 probes on the test split, 1,275 on the unfiltered)** | `stamir/ex1-passes-amir-teacher` (7 files) |
| PA2 | Amir; chained, notebook B | passes: decoded tests E7 B2, E8 B2 | D, A, `g2-b2-seed0-pruned-s4`, `stamir/e8-b2-seed0` | about 1.5 h; **reported 2026-12-11: every pass exit 0; decoded tests of E7 B2 and E8 B2 written (678 / 1,275 probes)** | `stamir/ex1-passes-amir-e8` (4 files) |
| PA3 | Amir; chained, notebook B | passes: decoded tests E10Q (a 2B row) | D, `e10-seed0-adapter`, `stamir/e10q-seed0` | about 0.8 h; **reported 2026-12-11: every pass exit 0; decoded tests of E10Q written (678 / 1,275 probes)** | `stamir/ex1-passes-amir-e10q` (2 files) |
| PC1 | account 3 | passes: validation E5 Taylor, E6, E7U, E5R (skipped if its file is attached); decoded tests E5R, E7U | D, A, `g2-b2-seed0-pruned-s2` (E5 Taylor and E6), `-s5`, `-s5b` (corrected 2026-12-08: no `-s2b` exists; `e5r-b2-test-outcomes` was never seen, so E5R's validation pass runs) | about 3.8 h; **ran 2026-12-09: every pass exit 0; validation E5 Taylor 113 rows, E6 101, E7U 113, E5R 95, largest difference 0 in all; the save failed (no Secrets), re-saved on CPU from the notebook output** | `alexbd79/ex1-passes-acc3-b2a` (re-saved on CPU) |
| PC2 | account 3 | passes: decoded tests E5 magnitude, activation, Taylor, E6 at B2 | D, A, `g2-b2-seed0-pruned-s1a`, `-s1b`, `-s2` (E5 Taylor and E6) | about 2.8 h; **ran 2026-12-09: every pass exit 0; the save failed (no Secrets; `alexbd79/notebook0c08deaf28/6`). Corrected 2026-12-27: the re-save on CPU (`alexbd79/notebook32cf0815c2/1`) failed too, also without Secrets, so the dataset was never saved; it is being recovered from version 6** | `alexbd79/ex1-passes-acc3-b2b` (exists since 2026-12-27) |
| PC3 | account 3 | passes: E3 `w4`, `w8`, `w8a8` audit-only (val, test, unfiltered); decoded tests E3 x 4 | D, A, `e3-seed0-handoff`, `e3-seed0-awq` | about 5.5 h (9 audit passes about 10 min each; `awq_w4` decodes about 3x slower, its kernel); **ran 2026-12-09: every pass exit 0; the audit-only passes of `w4`, `w8`, `w8a8` reproduce the saved audit flips (largest difference 0 on all three splits)** | `alexbd79/ex1-passes-acc3-e3` (DATASET OK, 17 files) |
| 3g | account 3 (CPU) | RC-EX1 cell (3g): the native readout on validation; **done, committed 2026-12-08** | D, `fbr-probe-answers-acc3` | 10-15 min | nothing; send the zip |
| C1 | Soheil (CPU), last; with EX1 in one notebook, `SESSIONS_2026-12-25_analyses.md` | RC-C1 (its card) | D and the 28 datasets of its section 2a | CPU | nothing; send the zip |
| EX1 | any account that reads every dataset (CPU), last | RC-EX1 cell (3d), the full pass | its section 3d list plus every `ex1-passes-*`, `fbr-registered-val-outcomes`, `e10-seed0-outcomes`, `stamir/e10q-seed0`, `stamir/e8-b1-seed0`, `stamir/e8-b2-seed0`, `stamir/e8-b3-seed0`, the B1 / B3 grid datasets, the A-series datasets, `alexbd79/e4-seed0-outcomes` (2026-12-18; was "the last `e4-seed0-s<n>`") | 15-30 min | nothing; send the zip |

**Hours per account (GPU, estimates; schedule of 2026-12-07; the FBR follow-up of section 5
not included).** Soheil: E4 about 19 after T1 (2026-12-08: T2 about 9.5 h, the final session
about 10 h), passes 5.9 = about 24.9 h, over more than one
week. Amir: passes 5.9, E8-B1 and E8-B3 8.4 = about 14.3 h (Soheil shares `e7-b1-seed0` and
`e7-b3-seed0` with him, read). Account 3: about 12.1 h (PC1-PC3). With section 5: Soheil about
28.9 h, Amir about 24.8 h, account 3 about 26.1 h, plus F1 on CPU. Their reports (G9, G10 of 2026-11-25) predate `--save-dataset` and have no "Saved
as a dataset" line, so whether they are shared is not recorded; Soheil checks the datasets'
Sharing tab.

**`e7-b1-seed0` did not exist (2026-12-08).** G9 ran as version 27 of
`soheiljafarifard/notebook26cc517c8a`, a notebook later reused for E4 T1, so attaching the
notebook gave E4's output. Soheil rebuilds the dataset from that version's output before
notebook A and PS1 run:

```bash
kaggle kernels output soheiljafarifard/notebook26cc517c8a/27 --file-pattern "^handoff/" --page-size 200
python scripts/save_dataset.py --name e7-b1-seed0 --src <the downloaded handoff/ folder>
```

and sends the `DATASET` line. G10 (E7 B3) also predates `--save-dataset`: before notebook A,
Soheil opens `e7-b3-seed0` and checks that it holds `handoff/E7_seed0_B3_pruned` and
`handoff/E7_seed0_B3_outcomes`. Rule from now on (team setup, section 4): one notebook per run,
never a new version of an old run's notebook. **Confirmed 2026-12-09:** PS1's input check verified
and linked `soheiljafarifard/e7-b1-seed0/handoff/E7_seed0_B1_pruned` and `..._B1_outcomes`, and
`soheiljafarifard/e7-b3-seed0/handoff/E7_seed0_B3_pruned` and `..._B3_outcomes`; E7 B1 and B3
decoded in PS1. Both datasets are complete; they still need sharing with Amir for notebook A.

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
**2026-12-11 (research lead):** `stamir/e8-b1-seed0`, `stamir/e8-b2-seed0` (Q1's, found by Amir),
`stamir/e8-b3-seed0` and the passes datasets of notebook A, PA1-PA3 and PC1-PC3 are shared with
all three accounts. Sharing with Soheil of the others in this paragraph is still not recorded.

**Datasets whose names are not recorded here; their owners confirm they still exist.**
- The B2 test outcomes of E5 magnitude and activation (Soheil), E5 Taylor and E6 (account 3) and
  E7 (Amir): RC-C1 stops without them. If one is gone: the arm's two test passes again from its
  pruned dataset (`06_evaluate.py ... -o evaluation.split=test` and `test_unfiltered`, as in
  cell X1 with that arm's `--exp`), about 1.4 h per arm (32 + 50 min measured).
- RC-E9's outputs dataset (Amir; E9's outcomes of all three splits, read by RC-EX1): if it is
  gone, PA1's three E9 lines drop `--audit-only` (the full passes then write the outcomes and
  the audit margins), about 3 h more (E9's validation pass took 56 min).

**Not in this plan:** PolypGen (RC-X2, blocked on the download). The FBR follow-up (confirmed
2026-12-07) is section 5.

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

PS3 (account 3 since 2026-12-18, after E4's evaluation-only session, RC-E4 card, section 7, which
ran 2026-12-17; its second line stops the cell if gptqmodel does not import, 2026-12-17). Attach
`medcompress-data`, `e2-seed0-adapter` and `soheiljafarifard/e4-seed0-quantized` (not
`e4-seed0-outcomes`: the decoding loads the model); T4; Internet and Secrets on, with
`MEDCOMPRESS_SHARE_WITH` = `soheiljafarifard,stamir`:

```bash
SLUG=ex1-passes-acc3-e4
python -c "import sys; from medcompress.utils.kaggle import check_quantization_imports as c; sys.exit('; '.join(c()) or 0)" || exit 1
JOBS=(
  "0|fbr_probe_answers.py --exp E4 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E4 --any-split -o evaluation.split=test_unfiltered"
)
```

**PS3-save: not needed (2026-12-25; section 1). Do not run it; kept as the record.**

**PS3-save (account 3, CPU; 2026-12-23): is `ex1-passes-acc3-e4` this run's result?** PS3's log shows both
passes done and the save refused, because the dataset exists already: an earlier launch may have saved it. A
passes dataset holds no manifest (only the files the passes wrote), so its commit and inputs cannot be read
from it. The cell compares the files themselves instead, by SHA-256, and prints names, sizes and digests only.
It never opens them (the files hold no time, path or commit, so the same answers give the same bytes). It ends in
one of four ways:

- `SAME`: the dataset holds both files, byte for byte this run's. It is PS3's result; nothing is saved.
- `INCOMPLETE`: a file is missing in the dataset. This run's files are saved as a new version of it.
- `DIFFERENT`: both files are there and at least one differs. This run's files are saved as a new version (the
  research lead's rule, 2026-12-23); the dataset keeps its earlier version, and both digests are printed.
- Any `STOP`: nothing was saved; send the lines and wait.

**`SRC`, the one line to change** (`OWNER/NOTEBOOK/VERSION`, as in the notebook's address): on account 3, the
version of the PS3 notebook whose log ends with `DATASET ERROR: alexbd79/ex1-passes-acc3-e4 already exists`
and whose output has `passes/fbr/probe_answers/E4/nobudget/seed0/`. No record here names it. An earlier version
(or notebook) whose log ends with `DATASET OK alexbd79/ex1-passes-acc3-e4` is the launch that made the dataset.

A new private notebook on account 3; no GPU; Internet on; Secrets attached (`MEDCOMPRESS_SHARE_WITH` =
`soheiljafarifard,stamir`); no input.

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
pip install -q "kaggle==2.2.5" six                              # the Kaggle client save_dataset.py is tested with
SRC=alexbd79/NOTEBOOK/VERSION     # the PS3 version whose save was refused
NAME=ex1-passes-acc3-e4
TMP=/kaggle/temp/ps3; rm -rf "$TMP"; mkdir -p "$TMP/run" "$TMP/dataset"
python - "$SRC" "$NAME" "$TMP" <<'PY'
import hashlib, subprocess, sys
from pathlib import Path
sys.path.insert(0, "src")
from medcompress.utils.kaggle_dataset import (
    DatasetError, api_user, check_login, kaggle_api, list_files, load_credentials)
src, name, tmp = sys.argv[1], sys.argv[2], Path(sys.argv[3])
folder = "fbr/probe_answers/E4/nobudget/seed0/"
want = [folder + "probe_answers_test.npz", folder + "probe_answers_test_unfiltered.npz"]
def stop(text):
    print(f"STOP: {text}; nothing was saved", flush=True)
    sys.exit(1)
def digests(root):   # the wanted files under root: size and SHA-256, never opened as arrays
    found = {}
    for w in want:
        hits = [p for p in root.rglob("*.npz") if p.as_posix().endswith("/" + w)]
        if len(hits) == 1:
            data = hits[0].read_bytes()
            found[w] = (len(data), hashlib.sha256(data).hexdigest())
    return found
try:
    given = load_credentials()   # the Kaggle Secrets, into this process only; never printed
    api = kaggle_api()
    me = api_user(api, given)
    check_login(api)
    if me != "alexbd79":
        stop(f"this is {me}'s account; run it on alexbd79's")
    listed = list_files(api, f"{me}/{name}")
except DatasetError as exc:
    stop(exc)
print(f"{me}/{name} holds {len(listed)} files:")
for f, size in sorted(listed.items()):
    print(f"  {f}  ({size} bytes)")
if subprocess.call(["kaggle", "kernels", "output", src, "-p", str(tmp / "run"),
                    "--file-pattern", "^passes/fbr/probe_answers/E4/"], stdout=subprocess.DEVNULL):
    stop(f"kaggle kernels output failed (is {src} this account's, with that version?)")
run = digests(tmp / "run")
print(f"{src} wrote:")
for w, (size, sha) in run.items():
    print(f"  {w}  ({size} bytes)  {sha}")
if len(run) != 2:
    stop(f"{src} kept {len(run)} of the 2 files: another version")
missing = [w for w in want if not any(("/" + f).endswith("/" + w) for f in listed)]
if missing:
    print(f"INCOMPLETE: the dataset lacks {', '.join(missing)}", flush=True)
    sys.exit(3)
api.dataset_download_files(f"{me}/{name}", path=str(tmp / "dataset"), quiet=True, unzip=True)
old = digests(tmp / "dataset")
print("the dataset's copies:")
for w, (size, sha) in old.items():
    print(f"  {w}  ({size} bytes)  {sha}")
if len(old) != 2:
    stop("the dataset's two files could not be read back")
if old != run:
    print("DIFFERENT: not this run's files under the same names", flush=True)
    sys.exit(3)
print("SAME: the dataset holds this run's two files, byte for byte; nothing to save")
PY
CODE=$?
[ "$CODE" = 3 ] || exit "$CODE"
python scripts/save_dataset.py --name "$NAME" --src "$TMP/run/passes" --new-version
```

Send the whole output, and the `commit:` line at the top of that PS3 version's own log (and of the version that
made the dataset, if there is one). Do not send `passes.txt`: it holds a count from the test split that the
summary leaves out. Not tested here: the two downloads; the rest ran with a stand-in client.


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

0. Done by 2026-12-09: X1b, PS2, PS1, PC1, PC2 (PC1's and PC2's datasets being re-saved on
   account 3, which now has its keys; PC2's re-save failed, corrected 2026-12-27, section 1), F0 (it fits: F2-F9 go ahead, section 5), E8-B1 and E8-B3
   (Amir's notebook A; committed), E4 T2 (the final session is running), PC3, notebook S (F2, F3;
   committed). The rebuild check stays on the CPU (research lead, 2026-12-09). By 2026-12-11:
   PA1-PA3 (notebook B: every pass exit 0), notebook A's passes datasets, PC1's
   re-save (PC2's failed: corrected 2026-12-27); what RC-C1 and RC-EX1 still lack is in section 1's block of 2026-12-11.
1. Now: X3c-E5R and X3c-E7U (CPU; once Soheil has found the section 3c notebook versions); X1b is saved (2026-12-08); Soheil's order: PS2 (about 1.1 h:
   the first decoding of a test split on Kaggle; the other decoding rows wait for its summary)
   alongside E4 T2 (rerun on the fix of 2026-12-08, `MEDCOMPRESS_STOP_AFTER_HOURS=9.5`), then F0
   (section 5), then E4's final session; notebook S of section 7 (F2, F3). Account 3: notebook C of
section 7 (F6-F8, F1 inside it) alongside PC3. After T2,
   Soheil prints `progress.json` from `e4-seed0-s2` (RC-E4 card) and sends it.
2. After PS2's summary: PS1, PC1-PC3. Amir: notebooks A and B of section 6 at the same time
   (research lead, 2026-12-08); A needs `e7-b1-seed0` rebuilt and `e7-b3-seed0` checked (section
   2) and shared with him; then notebook A of section 7 (F4, F5, F9). The follow-up's chained
   notebooks are in section 7.
3. E4 (2026-12-17): its final session trained but did not evaluate; Soheil commits that zip's
   files, runs the evaluation-only cell (RC-E4 card, section 7), then PS3.
4. Last, on CPU: C1 (RC-C1), then EX1 (RC-EX1's full pass). The follow-up does not hold them up
   (it is exploratory and read by neither).

## 5. The FBR follow-up (exploratory; the recovery data as a second factor)

**Exploratory, not part of the registered audit.** Pre-registration section 10, confirmation of
2026-12-07; decision file `docs/decisions/fbr_study_2026-11-22.md`, sections 15 and 16. The
carried recipe is sampling-only (margin coefficient 0, fixed in the code). Its effect is reported
beside the registered recovery's, within the pruning family and against the E2 reference, never
across families (the quantization arms get no recovery); the probe-task and format confounds
are stated wherever its results appear (section 15.4). RC-C1 and RC-EX1 do not read it.

**What one run does** (`scripts/fbr_followup.py`, `compression/fbr_followup.py`): the arm's pruned
model rebuilt from E2 seed 0 and its committed `removal.json` (checked against the committed
parameter count; E2 itself for the reference, trained with E5's recovery section); a new LoRA r16,
schedule `f2209e77fd79f33c`, 157 updates, 10 ordinary examples and 3 probe pairs per update; the
adapter saved before merging; the merged model's validation margins scored, the merged model
saved to a scratch folder; the adapter reloaded onto a freshly built start model, the full
validation pass run on it (thresholds fitted on all of validation, specificity 0.95,
`fit_thresholds`), and its margins compared with the trained model's (largest difference at most
0.05, approved by the research lead on 2026-12-07; else the merged model is evaluated and saved instead); the hand-off `FBRF_<label>_seed0_model`
exported **before** any test; then the filtered and the unfiltered test, each once, with the
validation thresholds unchanged; their outcomes as `FBRF_<label>_seed0_tests`. The log prints row
counts for the tests, never a metric.

**Evaluated once.** The script refuses a model that has any rows file, and a test whose rows file
exists. Every session is a fresh clone, so the guard holds across sessions only once the rows are
committed: send each zip as soon as its session ends, and do not run a model's cell again before
its rows are in the repository. Nothing is retrained or re-thresholded after a test result is
read.

**Inputs.** Every run attaches **D** `medcompress-data`, **A** `e2-seed0-adapter`, **C**
`e0-teacher-cache` and **M** `fbr-e2-margins-v2`; the rebuild check attaches A only. **No
`g2-b2-seed0-pruned-*` dataset is an input**: the start model is rebuilt from E2 seed 0 and the
committed `removal.json`, as in the pilot. For the record, their owners as recorded:
`g2-b2-seed0-pruned-s1a` (E5 magnitude), `-s1b` (E5 activation) and `-s4` (E7) are Soheil's
(`soheiljafarifard`, cell (v-a)'s log); `-s2` (E5 Taylor) is account 3's (`alexbd79`); the owners
of `-s5` (E5R) and `-s5b` (E7U) are not recorded here. **Corrected 2026-12-08 (research lead,
from the input paths in the logs):** `-s1a`, `-s1b`, `-s4` and `-s5b` are `soheiljafarifard`'s;
`-s2` (E5 Taylor and E6; there is no `-s2b`) and `-s5` are `alexbd79`'s. **To share:** Soheil shares
`fbr-e2-margins-v2` with Amir and `alexbd79` (account 3) (research lead, 2026-12-07); D, A and C are already read
by those accounts (RC-G2, the pilot), checked on each dataset's Sharing tab. Each run saves its
own dataset; nothing else needs sharing until PolypGen.

| # | Account | What | ARM / LABEL | Estimate | Save as |
|---|---|---|---|---|---|
| F0 | Soheil, one T4, **first** | the E2 reference's memory smoke: 10 updates, the save, the reload and the validation margins; reports both peaks; no rows; **ran 2026-12-09: passed (below)** | cell F0 | about 0.5 h | nothing; send the summary |
| F1 | inside notebooks A and C of section 7 (research lead, 2026-12-09), on the CPU; **done: E5R and E6 (notebook C, 2026-12-15), E6 (before F8, 2026-12-17), E7U (notebook A, 2026-12-13)** | the rebuild check of E6, E5R and E7U, each before its own model | section 7 | not measured (CPU of a GPU notebook) | nothing; in the summaries |
| F2 | Soheil (F0 fits, 2026-12-09); chained notebook S (section 7) | the E2 reference | `E2` / `e2` | about 3.5 h | `fbrf-e2-seed0` |
| F3 | Soheil, notebook S (section 7) | E5 activation | `E5 --variant activation --budget B2` / `e5-activation` | about 3.5 h | `fbrf-e5-activation-seed0` |
| F4 | Amir, notebook A (section 7); **done 2026-12-15** | E5 Taylor | `E5 --variant taylor --budget B2` / `e5-taylor` | about 3.5 h | `fbrf-e5-taylor-seed0` |
| F5 | Amir, notebook A (section 7); **done 2026-12-15** | E7 | `E7 --budget B2` / `e7` | about 3.5 h | `fbrf-e7-seed0` |
| F6 | account 3, notebook C (section 7); **done 2026-12-15** | E5 magnitude | `E5 --variant magnitude --budget B2` / `e5-magnitude` | about 3.5 h | `fbrf-e5-magnitude-seed0` |
| F7 | account 3, notebook C (section 7; its rebuild check first); **done 2026-12-15** | E5R | `E5R --budget B2` / `e5r` | about 3.5 h | `fbrf-e5r-seed0` |
| F8 | account 3, notebook C (section 7; its rebuild check first); crashed at the save 2026-12-15 (fixed); **run again alone by Amir, done 2026-12-17 (committed 2026-12-18; end of section 7)** | E6 | `E6 --budget B2` / `e6` | about 3.5 h | `fbrf-e6-seed0` |
| F9 | Amir, notebook A (section 7; its rebuild check first); **done 2026-12-15** | E7U | `E7U --budget B2` / `e7u` | about 3.5 h | `fbrf-e7u-seed0` |

**F0 ran (Soheil, one T4; 2026-12-09): it fits.** `start model E2: {'units': 0,
'parameters_after': 3754622976}`; 10 updates, 10 effective, none skipped (update 1: a loss-scale
overflow only, retried at a scale of 32768); 20.8 s per update. Step 10: `loss 0.4886 (ordinary
0.1769, probe CE 0.3117, Huber 0.0143)`: 0.1769 + 0.3117 = 0.4886, so the Huber term is logged but
not added, as the recipe requires (margin coefficient 0; `fbr.py` adds `coefficient x` the Huber
term to the loss and applies the pair gradient only for a coefficient above 0). `smoke E2:
training peak 12171885568 bytes, reload peak 8913780224 bytes, GPU total 15636037632 bytes`
(training 78% of the T4; above the pruned arms' 10.23-10.36 GB in the pilot, as E2 is not
pruned); reload check `{'ok': True, 'probes': 681, 'nonfinite_mismatched': 0,
'max_abs_difference': 0.0, 'tolerance': 0.05}`. So F2-F9 go ahead as planned (research lead,
2026-12-09): F2 Soheil; F3-F5 Amir after his chained notebooks; F6 account 3; F7-F9 account 3
after F1; then made three chained notebooks (section 7, 2026-12-09): S (Soheil) F2, F3; A
(Amir, after his section 6 notebooks) F4, F5, F9; C (account 3) F6, F7, F8. Estimate check: 157 updates at about 21 s is about 55 min of training (the pilot's
training took 0.81-1.01 h); the 3.5 h planning figure per model is kept.

**Hours (estimates, section 15.5: 3.5 h per model as the planning figure).** About 28 GPU h for
F2-F9 plus about 0.5 h for F0. Since 2026-12-09 three chained notebooks (section 7): Soheil about
7 h (S), Amir about 10.5 h (A), account 3 about 10.5 h (C), each under the 12 h limit; the single
cells below serve a model that a chain skipped or that failed.
The accounts are a proposal: any account can run any row once M is shared with it.

**Cell F0, the smoke** (Soheil, GPU T4, Internet on, Kaggle Secrets attached; attach D, A, C, M).
The cell of section 3 up to and including the `pip install -q "kaggle==2.2.5" six` line, then:

```bash
python scripts/find_inputs.py data > /dev/null || exit 1
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "STOP: fbr-e2-margins-v2 is not attached"; exit 1; }
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/fbr_followup.py --exp E2 --seed 0 --data-root "$DATA" $FROM --margins "$MARGINS" \
  --smoke 10 2>&1 | tee /kaggle/working/followup_smoke.txt
echo "exit code: ${PIPESTATUS[0]}"
grep -E "start model|recipe:|smoke E2|Error|out of memory" /kaggle/working/followup_smoke.txt
cat results/exploratory/fbr_followup/E2/smoke.json
```

Send the grep lines and `smoke.json` (validation only: peaks, seconds per update, the reload
check). **It fits** if the cell ends with exit code 0 and `smoke E2: training peak ...`; the
pilot's pruned arms peaked at 10.23-10.36 GB of a T4's about 15.6 GB. **If it does not fit** (an
out-of-memory error or a non-zero exit code), stop: nothing else of section 5 runs, and the
research lead is told before anything changes.

**Cell F1, the rebuild check** (2026-12-09: folded into notebooks A and C of section 7; this
cell only if an arm's check is wanted on its own) (account 3; a CPU notebook, no accelerator, Internet on; attach
A only). The cell of section 3 up to and including the `pip install -q -e . --no-deps` line,
then:

```bash
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
for ARM in "E6 --budget B2" "E5R --budget B2" "E7U --budget B2"; do
  echo "== $ARM" | tee -a /kaggle/working/rebuild_check.txt
  python scripts/fbr_rebuild_check.py --exp $ARM --seed 0 $FROM 2>&1 | tee -a /kaggle/working/rebuild_check.txt
  echo "exit code: ${PIPESTATUS[0]}" | tee -a /kaggle/working/rebuild_check.txt
done
grep -E "^==|rebuild check|Error|exit code" /kaggle/working/rebuild_check.txt
```

Send the grep lines: each arm prints `rebuild check <arm> B2: {... 'parameters_after': ...,
'committed_parameters_after': ..., 'layers_checked': ...}` and exit code 0. The CPU path loads the
3B in fp16 into host memory (about 7.6 GB, three times); it is tested here on the tiny model only,
so whether a CPU notebook runs it is known only on Kaggle. If it fails for memory or time, the
same cell on a GPU notebook (drop `CUDA_VISIBLE_DEVICES=`) gives the same check.

**Cells F2-F9, one model per notebook** (GPU T4, Internet on, Kaggle Secrets attached; attach D,
A, C, M). The cell of section 3 up to and including the `pip install -q "kaggle==2.2.5" six`
line, then, with the row's `ARM` and `LABEL`:

```bash
python scripts/find_inputs.py data > /dev/null || exit 1
ARM="E5 --variant magnitude --budget B2"    # the row's ARM (F2: ARM="E2")
LABEL=e5-magnitude                           # the row's LABEL
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "STOP: fbr-e2-margins-v2 is not attached"; exit 1; }
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/fbr_followup.py --exp $ARM --seed 0 --data-root "$DATA" $FROM --margins "$MARGINS" \
  --handoff-dir /kaggle/working/handoff 2>&1 | tee /kaggle/working/fbr_followup.txt
echo "exit code: ${PIPESTATUS[0]}"
mkdir -p /kaggle/working/results_to_commit/results/exploratory
cp -r results/exploratory/fbr_followup /kaggle/working/results_to_commit/results/exploratory/
ls /kaggle/working/handoff                                       # the model, then the tests
python scripts/save_dataset.py --name "fbrf-$LABEL-seed0" --src /kaggle/working/handoff \
  2>&1 | tee -a /kaggle/working/fbr_followup.txt                  # never stops the cell
grep -E "start model|recipe:|reload check|validation pass|hand-off|^test|exit code|DATASET|Error" \
  /kaggle/working/fbr_followup.txt
cd /kaggle/working && zip -qr "results_FBRF_$LABEL.zip" results_to_commit fbr_followup.txt
ls -l "/kaggle/working/results_FBRF_$LABEL.zip"
```

Send `results_FBRF_<label>.zip` and the grep lines. The save step runs even if a test failed, so
the model hand-off exported before the tests is kept. **A session that stops after the hand-off
but before both tests** (the grep shows `hand-off FBRF_<label>_seed0_model` but not both `test`
lines): send the zip first (its validation rows get committed); then a new notebook attaches D, A
and `fbrf-<label>-seed0` and runs the same cell with `--tests-only` in place of `--margins
"$MARGINS"` (no retraining: it reloads the adapter, checks the validation margins and scores only
the missing test), saving as `fbrf-<label>-seed0-tests`.

**Committed back** (agent): `results/exploratory/fbr_followup/<label>/` (`followup_metrics.csv`,
`followup_metrics_test.csv`, `followup_metrics_test_unfiltered.csv`, `training.json`) unchanged,
SHA-256 checked, test rows by count only. Never the `.npz` files, the adapter or the model.

## 6. Chained notebooks: several rows in one notebook (2026-12-08)

Written by the research lead for Amir's five rows (`amir_5_chained.md`), reviewed against the code
on 2026-12-08. Two notebooks run at the same time; each runs its rows one after another. Each
row gets its own folder `/kaggle/working/rows/<row>` with its own output, checkpoint and cache
roots, its own hand-off folder, `results_to_commit/`, passes folder, zip and dataset. Each row's
`--from` list holds only the hand-offs inside its own datasets (a path containing
`/<dataset name>/` in `find_inputs.py handoffs`; PA3, the 2B, gets only `e10-seed0-adapter` and
`e10q-seed0`). A failed row does not stop the next one. A row is skipped when its estimate plus
45 min is more than what is left of the 12 h (bash's `$SECONDS`, from the start of the cell).

**What the review found (2026-12-08).**

- **Fixed in notebook A: a row's results files reached the next row's zip.** `run_card.py`
  copies every changed file of the clone's `results/`, `paper/` and `docs/results/` into
  `results_to_commit/` (`card_runner.collect_results`, by `git status`). E8-B1's results stayed
  in the clone, so E8-B3's zip and report would have held them too (shown in a dry run with a
  stub python). `row_env` now puts the clone back to its commit before each row; the reset comes
  before the card, so E8's decoding still finds what its card wrote. Notebook B is right as
  written (its passes never write a results file).
- **Added in notebook A: a hard stop 10 min before the 12 h** (`timeout` on the card and the
  decoding). E8-B3 can start as late as about 7 h, and a session cut off at 12 h may not keep its
  output (not checked here), which would lose E8-B1's zip. A stopped card exits with 124 and the
  summary says so. Notebook B (about 6 h) needs none. The summary line also gives the decoding's
  status.
- **Checked, right:**
  - `run_card.py` with an explicit `--from` list and no `--data-root` finds the shared data by its
    manifest and reads no other hand-off. `select_handoffs` ignores the E7 outcomes bundle (RC-E8
    reads the E2 adapter and E7's pruned model of the row's budget only), and the other budget's
    E7 is never in the list. `--save-dataset` saves `<out>/handoff` and the results zip is
    `<out>/results_<label>.zip`.
  - The card leaves E8's model in the row's checkpoint root, where the decoding finds it.
    Deleting that root after both `DATASET OK` lines is safe: exported hand-offs are hard links in
    `<out>/handoff`, and the only symlinks there point into `/kaggle/input`, so `rm -rf` removes
    the links, not the datasets.
  - The estimates match section 2 (E8 4.2 h; PA1 3.6 h; PA2 1.5 h; PA3 0.8 h). The cell's install
    lines are those of both single cells, so one environment serves every row.
  - The summaries cut the parse-failure counts as the single cells do, and the passes rows zip
    only the cut summary, never `passes.txt`.
- **Only Kaggle shows:** the mount paths, the two GPUs, how long each row takes, and the disk.

**Notebook A: E8-B1, then E8-B3 (Amir, T4 x2, about 8.4 h).** Attach `medcompress-data`,
`e2-seed0-adapter`, `e7-b1-seed0` (rebuilt, section 2) and `e7-b3-seed0`. Saves `e8-b1-seed0`,
`ex1-passes-e8-b1`, `e8-b3-seed0`, `ex1-passes-e8-b3`; zips `E8-B1_results_<label>.zip`,
`E8-B3_results_<label>.zip`.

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
DATA=$(python scripts/find_inputs.py data) || exit 1
ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
echo "$ALL"
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700                                         # Kaggle's 12 h; keep 45 min spare
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
from_list() {   # the row's dataset names -> its --from arguments (only hand-offs inside those datasets)
  local pat; pat=$(printf '%s|' "$@"); pat="/(${pat%|})/"
  echo "$ALL" | grep -E "$pat" | sed 's/^/--from /' | tr '\n' ' '
}
row_env() {     # each row gets its own output, checkpoint and cache roots: nothing is shared between rows
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do          # the clone back to its commit: run_card copies every
    git checkout -q -- "$D"; git clean -fdq -- "$D" # changed file there, so a row's results_to_commit
  done                                              # would also get the rows before it
}
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before the 12 h
note() { echo "$1" | tee -a "$SUMMARY"; }
e8_row() {      # $1 = B1 or B3: RC-E8 at that budget, then its test answers decoded while the model is on disk
  local B=$1 b; b=$(echo "$1" | tr 'A-Z' 'a-z'); local ROW=E8-$1
  time_ok 15120 || { note "$ROW: skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  local FROM; FROM=$(from_list e2-seed0-adapter "e7-$b-seed0")
  echo "== $ROW: $FROM"
  timeout -k 60 "$(stop_in)" python scripts/run_card.py --card RC-E8 --seed 0 --budget "$B" --out "$R" $FROM \
    --save-dataset "e8-$b-seed0" 2>&1 | tee "$R/card.txt"
  local CODE=${PIPESTATUS[0]}
  for Z in "$R"/results_*.zip; do [ -f "$Z" ] && cp "$Z" "/kaggle/working/${ROW}_$(basename "$Z")"; done
  [ "$CODE" = 0 ] || { note "$ROW: card failed (exit $CODE; 124 = stopped before the 12 h); decoding not run; see rows/$ROW/card.txt"; return; }
  local DEC=ok
  for SPLIT in test test_unfiltered; do
    CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$(stop_in)" python scripts/fbr_probe_answers.py --exp E8 --budget "$B" \
      --seed 0 --data-root "$DATA" $FROM --any-split -o evaluation.split=$SPLIT 2>&1 | tail -3 | sed -E 's/, [0-9]+ parse failures//'
    [ "${PIPESTATUS[0]}" = 0 ] || DEC="failed ($SPLIT)"
  done
  python scripts/save_dataset.py --name "ex1-passes-e8-$b" --src "$MEDCOMPRESS_OUTPUT_ROOT/fbr" 2>&1 | tee "$R/passes_dataset.txt"
  local D1 D2; D1=$(grep -o "DATASET [A-Z]*" "$R/card.txt" | tail -1); D2=$(grep -o "DATASET [A-Z]*" "$R/passes_dataset.txt" | tail -1)
  note "$ROW: card ok; decoding $DEC; e8-$b-seed0: ${D1:-no DATASET line}; ex1-passes-e8-$b: ${D2:-no DATASET line}"
  if [ "$D1" = "DATASET OK" ] && [ "$D2" = "DATASET OK" ]; then rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT"; fi   # saved: free the disk
}
e8_row B1
e8_row B3
echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Notebook B: PA1, PA2, PA3 (Amir, T4 x2, about 6 h).** Attach `medcompress-data`,
`e0-teacher-adapter`, `e9-seed0-quantized`, `e2-seed0-adapter`, `g2-b2-seed0-pruned-s4`,
`e8-b2-seed0`, `e10-seed0-adapter`, `e10q-seed0` (and RC-E9's outputs dataset if Amir still has
it). Saves `ex1-passes-amir-teacher`, `ex1-passes-amir-e8`, `ex1-passes-amir-e10q`; zips
`results_PA1.zip`, `results_PA2.zip`, `results_PA3.zip` (each holds only its row's cut summary).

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
DATA=$(python scripts/find_inputs.py data) || exit 1
ALL=$(python scripts/find_inputs.py handoffs)                   # every attached hand-off; each row takes only its own
echo "$ALL"
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700                                         # Kaggle's 12 h; keep 45 min spare
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
from_list() {   # the row's dataset names -> its --from arguments (only hand-offs inside those datasets)
  local pat; pat=$(printf '%s|' "$@"); pat="/(${pat%|})/"
  echo "$ALL" | grep -E "$pat" | sed 's/^/--from /' | tr '\n' ' '
}
row_env() {     # each row gets its own output, checkpoint and cache roots: nothing is shared between rows
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
}
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
note() { echo "$1" | tee -a "$SUMMARY"; }
run_passes() {  # uses ROW, SLUG, EST (seconds), DSETS (array), JOBS (array), PRE (optional line)
  time_ok "$EST" || { note "$ROW: skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  local FROM; FROM=$(from_list "${DSETS[@]}")
  [ -n "$FROM" ] || { note "$ROW: failed (none of ${DSETS[*]} attached)"; return; }
  echo "== $ROW: $FROM"
  [ -n "$PRE" ] && eval "$PRE"
  local LOG=$R/passes.txt STATUS=ok JOB GPUS CMD CODE
  for JOB in "${JOBS[@]}"; do
    [ -n "$JOB" ] || continue
    GPUS=${JOB%%|*}; CMD=${JOB#*|}
    echo "== $CMD (GPUs $GPUS)" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=$GPUS python scripts/$CMD --seed 0 --data-root "$DATA" $FROM 2>&1 | tee -a "$LOG"
    CODE=${PIPESTATUS[0]}; echo "exit code: $CODE" | tee -a "$LOG"
    [ "$CODE" = 0 ] || { echo "STOP: this pass failed; the passes after it did not run" | tee -a "$LOG"; STATUS="failed at: $CMD"; break; }
  done
  mkdir -p "$R/passes"
  for SUB in rescored fbr; do
    [ -d "$MEDCOMPRESS_OUTPUT_ROOT/$SUB" ] && cp -r "$MEDCOMPRESS_OUTPUT_ROOT/$SUB" "$R/passes/"
  done
  python scripts/save_dataset.py --name "$SLUG" --src "$R/passes" 2>&1 | tee -a "$LOG"
  local D; D=$(grep -o "DATASET [A-Z]*" "$LOG" | tail -1)
  note "$ROW: $STATUS; $SLUG: ${D:-no DATASET line}"
  grep -E "^==|wrote|largest difference|audit flips|exit code|STOP|Error|DATASET" "$LOG" \
    | sed -E 's/, [0-9]+ parse failures//' > "$R/summary_$ROW.txt"   # no test-split count in it
  echo "----- $ROW summary -----"; cat "$R/summary_$ROW.txt"
  (cd "$R" && zip -q "/kaggle/working/results_$ROW.zip" "summary_$ROW.txt")
  rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT"                         # the passes keep nothing there
}
# ---- PA1: E9 audit-only, decoded tests E0 and E9 (two GPUs) ----
ROW=PA1; SLUG=ex1-passes-amir-teacher; EST=13000
DSETS=(e0-teacher-adapter e9-seed0-quantized)
PRE='F=$(find /kaggle/input -path "*/E9/nobudget/seed0/outcomes_test.npz" | head -1); [ -n "$F" ] && mkdir -p "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget" && cp -r "$(dirname "$F")" "$MEDCOMPRESS_OUTPUT_ROOT/E9/nobudget/seed0"'
JOBS=(
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=val --audit-only"
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=test --audit-only"
  "0,1|save_outcomes.py --exp E9 -o evaluation.split=test_unfiltered --audit-only"
  "0,1|fbr_probe_answers.py --exp E0 --any-split -o evaluation.split=test"
  "0,1|fbr_probe_answers.py --exp E0 --any-split -o evaluation.split=test_unfiltered"
  "0,1|fbr_probe_answers.py --exp E9 --any-split -o evaluation.split=test"
  "0,1|fbr_probe_answers.py --exp E9 --any-split -o evaluation.split=test_unfiltered"
)
run_passes
# ---- PA2: decoded tests E7 B2, E8 B2 ----
ROW=PA2; SLUG=ex1-passes-amir-e8; EST=5400; PRE=
DSETS=(e2-seed0-adapter g2-b2-seed0-pruned-s4 e8-b2-seed0)
JOBS=(
  "0|fbr_probe_answers.py --exp E7 --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E7 --budget B2 --any-split -o evaluation.split=test_unfiltered"
  "0|fbr_probe_answers.py --exp E8 --budget B2 --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E8 --budget B2 --any-split -o evaluation.split=test_unfiltered"
)
run_passes
# ---- PA3: decoded tests E10Q (the 2B: only its own two datasets) ----
ROW=PA3; SLUG=ex1-passes-amir-e10q; EST=2900; PRE=
DSETS=(e10-seed0-adapter e10q-seed0)
JOBS=(
  "0|fbr_probe_answers.py --exp E10Q --any-split -o evaluation.split=test"
  "0|fbr_probe_answers.py --exp E10Q --any-split -o evaluation.split=test_unfiltered"
)
run_passes
echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

Both: a new notebook, GPU T4 x2, Internet on, the Secrets `KAGGLE_USERNAME`, `KAGGLE_KEY` and
`MEDCOMPRESS_SHARE_WITH` on; the cell as the only cell; Save Version, then Save & Run All. Send
every zip at the top level of the output and the `===== SUMMARY =====` block (with the
`----- PA... summary -----` blocks in B); never `passes.txt` or the full log.

**The chained option for Soheil's and account 3's rows.** The same cell, with the row calls
changed: a card row as notebook A's `e8_row` (`run_card.py ... --out "$R" $FROM
--save-dataset <slug>`, the zip copied to the top level), a passes row as notebook B's
`run_passes` (its `ROW`, `SLUG`, `EST` in seconds, `DSETS`, `JOBS`, `PRE`). Keep `row_env` with the
clone's reset in every chained cell that has a card row, and the hard stop when a row can start
late in the 12 h. List each row's own datasets in its `from_list` / `DSETS` (a 2B row never
lists a 3B dataset). Chain only rows whose estimates plus 45 min each fit in 12 h. PC1's line
that skips E5R's validation pass searches all of `/kaggle/input` for E5R's outcomes; keep only
PC1's own datasets attached with it, or give it its own notebook.

## 7. The follow-up F2-F9 as three chained notebooks (2026-12-09)

Written by the research lead (`followup_chained.md`) after section 6's pattern, reviewed against
the code on 2026-12-09. One notebook per account, its models one after another; each model has
its own path roots under `/kaggle/working/rows/<row>`, starts from the clone's committed
`results/`, `paper/` and `docs/results/`, passes `--handoff-dir <row>/handoff`, saves its own
`fbrf-<label>-seed0` and zips `results_FBRF_<label>.zip` (its `results_to_commit/` and its log).
Each `--from` is `e2-seed0-adapter` and `e0-teacher-cache` only. A failed model does not stop
the next; a model starts only if 3.5 h plus 45 min is left of the 12 h; a hard stop 10 min before
the 12 h. F1 (the rebuild check of E6, E5R and E7U) runs inside notebooks A and C, before each
of those arms, and a failed check skips that arm: F1 does not run on its own.

| Notebook | Account | Models | Estimate |
|---|---|---|---|
| S | Soheil, now (alongside E4 T2) | F2 (E2) then F3 (E5 activation) | about 7 h |
| A | Amir, after his two chained notebooks of section 6 | F4 (E5 Taylor), F5 (E7), F9 (E7U, with its rebuild check) | about 10.5 h |
| C | account 3, alongside PC3 | F6 (E5 magnitude), F7 (E5R), F8 (E6; both with their rebuild check) | about 10.5 h |

Every notebook: new, GPU T4, Internet on, Secrets switched on; attach exactly `medcompress-data`,
`e2-seed0-adapter`, `e0-teacher-cache`, `fbr-e2-margins-v2`; the cell is the only cell. Send every
`results_FBRF_<label>.zip`, the `===== SUMMARY =====` block and the `----- F<n> summary -----`
blocks.

**What the review found (2026-12-09).**

- **Checked, right:**
  - The guard against a second evaluation (`fbr_followup._refuse_existing`) looks for
    `results/exploratory/fbr_followup/<label>/followup_metrics*.csv` in the clone. The reset at
    each row (`git checkout` and `git clean` of the three folders) keeps every committed file and
    removes only the earlier rows' new files, and each row has its own label, so the guard sees
    exactly what the single cell sees. The dry run (a stub python and a fake clone) gave each zip
    its own model's rows only.
  - The model folder is `<checkpoint_root>/fbr_followup/<label>/seed0`, the merged model is saved
    to `<checkpoint_root>/fbr_followup/<label>/merged_scratch` for the reload check and removed
    after it (moved into the model folder only when the reloaded margins differ by more than
    0.05). Both are in the row's own checkpoint root. Deleting that root after `DATASET OK` is
    safe: the hand-off's files are hard links (`export_handoff`), and the only symlinks in the
    root point into `/kaggle/input` (the attached E2 adapter), so `rm -rf` removes links, never
    the datasets.
  - `fbr_rebuild_check.py --exp E6 --budget B2 --seed 0` (and E5R, E7U) is accepted: run here
    with a folder that is no hand-off, all three reach the input check and stop with exit 5 (a
    wrong argument would exit 2). The rebuild reads the E2 adapter from `--from`, the base model
    and the committed `removal.json`, `metrics.csv` and `removal_by_layer.csv`, never the shared
    data, so no `--data-root` is needed; it writes nothing.
- **Changed (notebooks A and C; S may run as written):**
  - **The check runs inside the row**, after the time check and after `row_env`, so it uses the
    row's own path roots and is not run for a row that would be skipped for time. As written, it
    ran in the previous row's roots (seen in the dry run), before the time check.
  - **After `DATASET OK` the row's `handoff/` is removed too.** Since the hand-off holds hard
    links, deleting the checkpoint root frees nothing while the hand-off still links the model.
    The adapter is small; but when the reload check falls back to the merged model (about 6-7.5
    GB), three rows would pass Kaggle's 20 GB working disk. Notebook S (two rows) stays under it
    even then.
  - **The input check asks for both datasets** (`e2-seed0-adapter` and `e0-teacher-cache`), each
    by name, not either one.
- **The rebuild check stays on the CPU, as decision file section 15.3 records it ("a CPU rebuild
  check first").** How long it takes on the CPU of a GPU notebook, and whether its host memory
  holds the 3B in fp16 (about 7.6 GB), is not known: it has run only on the tiny model here and
  never on Kaggle (F1 did not run). A check that fails for memory or time skips its arm (the
  summary says `rebuild check <arm>: failed`); the arm then gets a notebook of its own. Option
  for the research lead, not taken here: run it on the idle GPU (`CUDA_VISIBLE_DEVICES=0` in
  `rebuild_check`); it is the same check `fbr_followup.py` runs first on the GPU (`start_model`
  calls `fbr.rebuild_pruned`, which stops on a different parameter count or per-layer removal),
  so even without the separate check a failed rebuild stops its model within minutes, before any
  training.
- **Evaluated once, for a chain.** A model's rows reach the repository only when its zip is
  committed, so running a chain again would train and test its finished models again (the guard
  sees no rows in a fresh clone). Never run a chain twice: a skipped or failed model gets a new
  notebook with only its own `ROWS` line; a model stopped after its hand-off and before both
  tests uses `--tests-only` (section 5).
- **Timing:** notebook A's F9 starts only if F4 and F5 together leave 4.25 h (at the latest
  about 7.75 h into the session). F0 measured about 55 min of training per model; the 3.5 h
  planning figure includes the evaluation and both tests. If a model runs long, F9 (or F8) is
  skipped and runs in a notebook of its own.
- **Only Kaggle shows:** the run times, the disk, and the rebuild check's time on the GPU.

**Notebook S ran (Soheil, 2026-12-09; committed unchanged, SHA-256 checked, each row's own label
folder only).** F2 (E2) and F3 (E5 activation): exit 0, `DATASET OK soheiljafarifard/fbrf-e2-seed0`
and `soheiljafarifard/fbrf-e5-activation-seed0` (11 files each). Per model: 157 updates, 154
effective, skipped 35, 47 and 92 (a non-finite ordinary loss; the same three updates as in every
pilot run), update 1 retried for the loss scale; reload check passed (adapter, 681 probes,
largest margin difference 0.0); validation 113 rows. Training 57.5 / 50.4 min (peak 12.48 /
10.25 GB), validation and probe answers 39.8 / 35.7 min (peak 9.12 / 8.45 GB), tests 30.6 + 49.0 /
27.3 + 43.8 min: about 3.0 / 2.6 h per model, under the 3.5 h planning figure. F3 reproduces the
pilot's sampling-only E5 activation run on validation exactly (113 shared rows, largest difference
0: same recipe, schedule and seed). The GPU notebook had about 29 GB of host memory free
(`MEDCOMPRESS_MEM`), so the CPU rebuild check's 3B in fp16 (about 7.6 GB) fits.

**Notebook S (Soheil): F2, then F3.** (The research lead's cell, unchanged in behaviour for these
two rows, is also fine if it is already running.)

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
ROWS=(
  "F2|E2|e2"
  "F3|E5 --variant activation --budget B2|e5-activation"
)
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
DATA=$(python scripts/find_inputs.py data) || exit 1
ALL=$(python scripts/find_inputs.py handoffs); echo "$ALL"
FROM=$(echo "$ALL" | grep -E "/(e2-seed0-adapter|e0-teacher-cache)/" | sed 's/^/--from /' | tr '\n' ' ')
CHECK_FROM=$(echo "$ALL" | grep -E "/e2-seed0-adapter/" | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "STOP: fbr-e2-margins-v2 is not attached"; exit 1; }
for NEED in e2-seed0-adapter e0-teacher-cache; do
  echo "$FROM" | grep -q "/$NEED/" || { echo "STOP: $NEED is not attached"; exit 1; }
done
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700; EST=12600                              # 12 h; 45 min spare; about 3.5 h per model
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before 12 h
row_env() {     # own roots per row, and the clone's results back to its commit (keeps the committed-rows guard)
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do git checkout -q -- "$D"; git clean -fdq -- "$D"; done
}
declare -A REBUILT
rebuild_check() {   # $1 = E6 | E5R | E7U: the CPU rebuild check (cell F1; decision file 15.3), once per arm, in its row
  local A=$1
  [ -n "${REBUILT[$A]:-}" ] && return
  echo "== rebuild check $A" | tee -a /kaggle/working/rebuild_check.txt
  CUDA_VISIBLE_DEVICES= timeout -k 60 "$(stop_in)" python scripts/fbr_rebuild_check.py --exp $A --budget B2 --seed 0 $CHECK_FROM \
    2>&1 | tee -a /kaggle/working/rebuild_check.txt
  local C=${PIPESTATUS[0]}; echo "exit code: $C" | tee -a /kaggle/working/rebuild_check.txt
  if [ "$C" = 0 ]; then REBUILT[$A]=ok; else REBUILT[$A]=failed; fi
  note "rebuild check $A: ${REBUILT[$A]} (exit $C)"
}
followup_row() {    # "ROW|ARM|LABEL": one follow-up model, its own hand-off, dataset and zip
  local ROW ARM LABEL; IFS='|' read -r ROW ARM LABEL <<< "$1"
  local BASE=${ARM%% *}
  time_ok "$EST" || { note "$ROW ($LABEL): skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  case "$BASE" in E6|E5R|E7U)
    rebuild_check "$BASE"
    [ "${REBUILT[$BASE]}" = ok ] || { note "$ROW ($LABEL): skipped (rebuild check failed)"; return; } ;;
  esac
  local LOG=$R/fbr_followup.txt
  echo "== $ROW: $ARM ($LABEL)" | tee "$LOG"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$(stop_in)" python scripts/fbr_followup.py --exp $ARM --seed 0 \
    --data-root "$DATA" $FROM --margins "$MARGINS" --handoff-dir "$R/handoff" 2>&1 | tee -a "$LOG"
  local CODE=${PIPESTATUS[0]}; echo "exit code: $CODE" | tee -a "$LOG"
  mkdir -p "$R/results_to_commit/results/exploratory"
  [ -d results/exploratory/fbr_followup ] && cp -r results/exploratory/fbr_followup "$R/results_to_commit/results/exploratory/"
  ls "$R/handoff" 2>/dev/null
  local D="no hand-off to save"
  if [ -n "$(ls -A "$R/handoff" 2>/dev/null)" ]; then
    python scripts/save_dataset.py --name "fbrf-$LABEL-seed0" --src "$R/handoff" 2>&1 | tee -a "$LOG"
    D=$(grep -o "DATASET [A-Z]*" "$LOG" | tail -1)
  fi
  (cd "$R" && zip -qr "/kaggle/working/results_FBRF_$LABEL.zip" results_to_commit fbr_followup.txt)
  local WHY=""; [ "$CODE" = 124 ] && WHY=" (stopped before the 12 h)"
  note "$ROW ($LABEL): exit $CODE$WHY; fbrf-$LABEL-seed0: ${D:-no DATASET line}"
  echo "----- $ROW summary -----"
  grep -E "start model|recipe:|reload check|validation pass|hand-off|^test|exit code|DATASET|Error" "$LOG"
  if [ "$D" = "DATASET OK" ]; then rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"; fi   # saved: free the disk (the hand-off holds hard links to the model)
}
for ROWSPEC in "${ROWS[@]}"; do followup_row "$ROWSPEC"; done
echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Notebook A (Amir): F4, F5, then F9.**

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
ROWS=(
  "F4|E5 --variant taylor --budget B2|e5-taylor"
  "F5|E7 --budget B2|e7"
  "F9|E7U --budget B2|e7u"
)
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
DATA=$(python scripts/find_inputs.py data) || exit 1
ALL=$(python scripts/find_inputs.py handoffs); echo "$ALL"
FROM=$(echo "$ALL" | grep -E "/(e2-seed0-adapter|e0-teacher-cache)/" | sed 's/^/--from /' | tr '\n' ' ')
CHECK_FROM=$(echo "$ALL" | grep -E "/e2-seed0-adapter/" | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "STOP: fbr-e2-margins-v2 is not attached"; exit 1; }
for NEED in e2-seed0-adapter e0-teacher-cache; do
  echo "$FROM" | grep -q "/$NEED/" || { echo "STOP: $NEED is not attached"; exit 1; }
done
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700; EST=12600                              # 12 h; 45 min spare; about 3.5 h per model
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before 12 h
row_env() {     # own roots per row, and the clone's results back to its commit (keeps the committed-rows guard)
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do git checkout -q -- "$D"; git clean -fdq -- "$D"; done
}
declare -A REBUILT
rebuild_check() {   # $1 = E6 | E5R | E7U: the CPU rebuild check (cell F1; decision file 15.3), once per arm, in its row
  local A=$1
  [ -n "${REBUILT[$A]:-}" ] && return
  echo "== rebuild check $A" | tee -a /kaggle/working/rebuild_check.txt
  CUDA_VISIBLE_DEVICES= timeout -k 60 "$(stop_in)" python scripts/fbr_rebuild_check.py --exp $A --budget B2 --seed 0 $CHECK_FROM \
    2>&1 | tee -a /kaggle/working/rebuild_check.txt
  local C=${PIPESTATUS[0]}; echo "exit code: $C" | tee -a /kaggle/working/rebuild_check.txt
  if [ "$C" = 0 ]; then REBUILT[$A]=ok; else REBUILT[$A]=failed; fi
  note "rebuild check $A: ${REBUILT[$A]} (exit $C)"
}
followup_row() {    # "ROW|ARM|LABEL": one follow-up model, its own hand-off, dataset and zip
  local ROW ARM LABEL; IFS='|' read -r ROW ARM LABEL <<< "$1"
  local BASE=${ARM%% *}
  time_ok "$EST" || { note "$ROW ($LABEL): skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  case "$BASE" in E6|E5R|E7U)
    rebuild_check "$BASE"
    [ "${REBUILT[$BASE]}" = ok ] || { note "$ROW ($LABEL): skipped (rebuild check failed)"; return; } ;;
  esac
  local LOG=$R/fbr_followup.txt
  echo "== $ROW: $ARM ($LABEL)" | tee "$LOG"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$(stop_in)" python scripts/fbr_followup.py --exp $ARM --seed 0 \
    --data-root "$DATA" $FROM --margins "$MARGINS" --handoff-dir "$R/handoff" 2>&1 | tee -a "$LOG"
  local CODE=${PIPESTATUS[0]}; echo "exit code: $CODE" | tee -a "$LOG"
  mkdir -p "$R/results_to_commit/results/exploratory"
  [ -d results/exploratory/fbr_followup ] && cp -r results/exploratory/fbr_followup "$R/results_to_commit/results/exploratory/"
  ls "$R/handoff" 2>/dev/null
  local D="no hand-off to save"
  if [ -n "$(ls -A "$R/handoff" 2>/dev/null)" ]; then
    python scripts/save_dataset.py --name "fbrf-$LABEL-seed0" --src "$R/handoff" 2>&1 | tee -a "$LOG"
    D=$(grep -o "DATASET [A-Z]*" "$LOG" | tail -1)
  fi
  (cd "$R" && zip -qr "/kaggle/working/results_FBRF_$LABEL.zip" results_to_commit fbr_followup.txt)
  local WHY=""; [ "$CODE" = 124 ] && WHY=" (stopped before the 12 h)"
  note "$ROW ($LABEL): exit $CODE$WHY; fbrf-$LABEL-seed0: ${D:-no DATASET line}"
  echo "----- $ROW summary -----"
  grep -E "start model|recipe:|reload check|validation pass|hand-off|^test|exit code|DATASET|Error" "$LOG"
  if [ "$D" = "DATASET OK" ]; then rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"; fi   # saved: free the disk (the hand-off holds hard links to the model)
}
for ROWSPEC in "${ROWS[@]}"; do followup_row "$ROWSPEC"; done
echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

**Notebook C (account 3): F6, F7, then F8.**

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
ROWS=(
  "F6|E5 --variant magnitude --budget B2|e5-magnitude"
  "F7|E5R --budget B2|e5r"
  "F8|E6 --budget B2|e6"
)
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
DATA=$(python scripts/find_inputs.py data) || exit 1
ALL=$(python scripts/find_inputs.py handoffs); echo "$ALL"
FROM=$(echo "$ALL" | grep -E "/(e2-seed0-adapter|e0-teacher-cache)/" | sed 's/^/--from /' | tr '\n' ' ')
CHECK_FROM=$(echo "$ALL" | grep -E "/e2-seed0-adapter/" | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "STOP: fbr-e2-margins-v2 is not attached"; exit 1; }
for NEED in e2-seed0-adapter e0-teacher-cache; do
  echo "$FROM" | grep -q "/$NEED/" || { echo "STOP: $NEED is not attached"; exit 1; }
done
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=43200; MARGIN=2700; EST=12600                              # 12 h; 45 min spare; about 3.5 h per model
SUMMARY=/kaggle/working/chain_summary.txt; : > "$SUMMARY"
note() { echo "$1" | tee -a "$SUMMARY"; }
time_ok() { [ $(( $1 + MARGIN )) -le $(( LIMIT - SECONDS )) ]; }
stop_in() { local s=$(( LIMIT - SECONDS - 600 )); [ $s -gt 60 ] || s=60; echo "${s}s"; }  # hard stop 10 min before 12 h
row_env() {     # own roots per row, and the clone's results back to its commit (keeps the committed-rows guard)
  R=/kaggle/working/rows/$1; rm -rf "$R"; mkdir -p "$R"
  export MEDCOMPRESS_OUTPUT_ROOT=$R/outputs MEDCOMPRESS_CHECKPOINT_ROOT=$R/checkpoints MEDCOMPRESS_CACHE_ROOT=$R/cache
  for D in results paper docs/results; do git checkout -q -- "$D"; git clean -fdq -- "$D"; done
}
declare -A REBUILT
rebuild_check() {   # $1 = E6 | E5R | E7U: the CPU rebuild check (cell F1; decision file 15.3), once per arm, in its row
  local A=$1
  [ -n "${REBUILT[$A]:-}" ] && return
  echo "== rebuild check $A" | tee -a /kaggle/working/rebuild_check.txt
  CUDA_VISIBLE_DEVICES= timeout -k 60 "$(stop_in)" python scripts/fbr_rebuild_check.py --exp $A --budget B2 --seed 0 $CHECK_FROM \
    2>&1 | tee -a /kaggle/working/rebuild_check.txt
  local C=${PIPESTATUS[0]}; echo "exit code: $C" | tee -a /kaggle/working/rebuild_check.txt
  if [ "$C" = 0 ]; then REBUILT[$A]=ok; else REBUILT[$A]=failed; fi
  note "rebuild check $A: ${REBUILT[$A]} (exit $C)"
}
followup_row() {    # "ROW|ARM|LABEL": one follow-up model, its own hand-off, dataset and zip
  local ROW ARM LABEL; IFS='|' read -r ROW ARM LABEL <<< "$1"
  local BASE=${ARM%% *}
  time_ok "$EST" || { note "$ROW ($LABEL): skipped (not enough of the 12 h left)"; return; }
  row_env "$ROW"
  case "$BASE" in E6|E5R|E7U)
    rebuild_check "$BASE"
    [ "${REBUILT[$BASE]}" = ok ] || { note "$ROW ($LABEL): skipped (rebuild check failed)"; return; } ;;
  esac
  local LOG=$R/fbr_followup.txt
  echo "== $ROW: $ARM ($LABEL)" | tee "$LOG"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$(stop_in)" python scripts/fbr_followup.py --exp $ARM --seed 0 \
    --data-root "$DATA" $FROM --margins "$MARGINS" --handoff-dir "$R/handoff" 2>&1 | tee -a "$LOG"
  local CODE=${PIPESTATUS[0]}; echo "exit code: $CODE" | tee -a "$LOG"
  mkdir -p "$R/results_to_commit/results/exploratory"
  [ -d results/exploratory/fbr_followup ] && cp -r results/exploratory/fbr_followup "$R/results_to_commit/results/exploratory/"
  ls "$R/handoff" 2>/dev/null
  local D="no hand-off to save"
  if [ -n "$(ls -A "$R/handoff" 2>/dev/null)" ]; then
    python scripts/save_dataset.py --name "fbrf-$LABEL-seed0" --src "$R/handoff" 2>&1 | tee -a "$LOG"
    D=$(grep -o "DATASET [A-Z]*" "$LOG" | tail -1)
  fi
  (cd "$R" && zip -qr "/kaggle/working/results_FBRF_$LABEL.zip" results_to_commit fbr_followup.txt)
  local WHY=""; [ "$CODE" = 124 ] && WHY=" (stopped before the 12 h)"
  note "$ROW ($LABEL): exit $CODE$WHY; fbrf-$LABEL-seed0: ${D:-no DATASET line}"
  echo "----- $ROW summary -----"
  grep -E "start model|recipe:|reload check|validation pass|hand-off|^test|exit code|DATASET|Error" "$LOG"
  if [ "$D" = "DATASET OK" ]; then rm -rf "$MEDCOMPRESS_CHECKPOINT_ROOT" "$R/handoff"; fi   # saved: free the disk (the hand-off holds hard links to the model)
}
for ROWSPEC in "${ROWS[@]}"; do followup_row "$ROWSPEC"; done
echo; echo "===== SUMMARY ====="; cat "$SUMMARY"; ls -l /kaggle/working/*.zip 2>/dev/null
```

Committed back per model as in section 5: `results/exploratory/fbr_followup/<label>/` unchanged,
SHA-256 checked, test rows by count only. A chain cloned after earlier follow-up rows were
committed puts their folders in every zip too; only the row's own label folder is committed.

**Notebooks A and C ran (received 2026-12-15; committed unchanged, SHA-256 checked, each row's
own label folder only; no test file opened).** Each zip also holds `E2/` and `E5_activation/`:
all 8 of those files in each of the six zips (F8's included) are byte-identical to the committed
blobs, so none is committed again.

| Row | Zip (SHA-256) | Committed | Rows |
|---|---|---|---|
| F4 (E5 Taylor; Amir) | `results_FBRF_e5-taylor.zip` (`38f1414add834bb8efdcb69486ace95c703f7faee64ea5035d0e38f39f98d3df`) | `results/exploratory/fbr_followup/E5_taylor/` (4 files) | validation 113, both tests 119 |
| F5 (E7; Amir) | `results_FBRF_e7.zip` (`8d085a9671ba2f2d5a6a0f69e6085b9b6fe082dde2100cdc972ee5935e13b650`) | `.../E7/` (4 files) | validation 113, both tests 119 |
| F9 (E7U; Amir) | `results_FBRF_e7u.zip` (`3a7b25146cfb67e1e544d6a0f592da48ffe937c18eb2deaf72bb9742907908eb`) | `.../E7U/` (4 files) | validation 113, both tests 119 |
| F6 (E5 magnitude; account 3) | `results_FBRF_e5-magnitude.zip` (`32d5ca6eb34b818de829e85abd19c51f9604b989a797c2c1e4f744662263cb6d`) | `.../E5_magnitude/` (4 files) | validation 110, both tests 119 |
| F7 (E5R; account 3) | `results_FBRF_e5r.zip` (`b9b19262ecc225abe33c2ed22c1f6d9c42b206f4846e380354e85c596fa1e913`) | `.../E5R/` (4 files) | validation 113, both tests 119 |
| F8 (E6; account 3) | `results_FBRF_e6.zip` (`97d9bd3393feb2008744f243c8efd0ed7c12934c9b221a695776758f23bc5b86`) | nothing (no E6 folder; crashed at the save) | - |
| F1 (notebook C) | `rebuild_check.txt` (`56ef402b3068dcb913a298c3dcc715473ff6a4502900a7dc8df090e842f686a6`) | `results/exploratory/fbr_followup/F1_rebuild_check_notebook_C.txt` | - |

- **F4, F5, F9, F6, F7 (logs and `training.json`):** exit 0; 157 updates, 154 effective, skipped
  35, 47 and 92 (a non-finite ordinary loss, as F2 and F3); retried for the loss scale: F4 [1]
  (2 retries), F5 [26], F9 none, F6 [1] (2 retries), F7 [1, 6]; reload check ok (adapter, 681
  probes, largest margin difference 0.0); start models 957 / 885 / 957 / 957 / 957 units with
  `parameters_after` equal to the committed one (3,002,007,552; E7 3,015,362,816). Datasets
  `stamir/fbrf-e5-taylor-seed0`, `stamir/fbrf-e7-seed0`, `stamir/fbrf-e7u-seed0`,
  `alexbd79/fbrf-e5-magnitude-seed0`, `alexbd79/fbrf-e5r-seed0`: each `DATASET OK` (11 files) and
  `SHARE OK shared (read) with soheiljafarifard, alexbd79` (account 3's secret lists itself, not
  `stamir`: Amir does not see F6's and F7's datasets until they are shared with him). F6's
  validation file has 110 rows, the others 113.
- **F1 in notebook C:** E5R B2 957 units, E6 B2 10 units, `parameters_after` 3,002,007,552 and
  2,983,853,056, both equal to the committed ones, exit 0. E7U's check (notebook A) is not in the
  zips: F9 ran, so by the cell it passed; its `rebuild_check.txt` and Amir's summary block arrived
  2026-12-18 (below, "Notebook A's records").
- **F8 (E6) crashed after training, at the save.** Training finished: 157 updates, 153
  effective, skipped [1, 35, 47, 92]; update 1 overflowed for the loss scale alone, was retried 3
  times (scales 32768, 16384, 8192), still overflowed and was skipped (causes
  `['scale_overflow', 'probe_gradient']`, scale 65536 to 4096), as the code does (decision file
  section 14, clarification of 2026-12-15). Then `save_merged` -> `_group_size`:
  `TypeError: int() argument must be ... not 'NoneType'`: E6 removes whole layers, so its
  channel-group size is None. Fixed (2026-12-15) as the registered recovery does
  (`recovery.NO_CHANNEL_GROUPS`); tests now run the save and load-back for all seven arms with
  their real unit settings and E6's whole follow-up after training (`tests/test_fbr_followup_torch.py`).
  No F8 result exists, so it runs again alone.

**Notebook C again: F8 alone (Amir, research lead, 2026-12-17; before: account 3; about 3.5 h).**
The same cell and inputs. The notebook C cell above with one line
in `ROWS`, run on a commit that holds the fix: the rebuild check of E6, then F8. Attach exactly
`medcompress-data`, `e2-seed0-adapter`, `e0-teacher-cache`, `fbr-e2-margins-v2`; GPU T4, Internet
on, Secrets on with `MEDCOMPRESS_SHARE_WITH` = `soheiljafarifard,alexbd79`. It saves
`stamir/fbrf-e6-seed0`.

```bash
ROWS=(
  "F8|E6 --budget B2|e6"
)
```

**F8 ran (Amir; received and committed 2026-12-18, unchanged, SHA-256 checked; no test file
opened).** `results_FBRF_e6 (1).zip` (`317fb8fc5e242078a0198536a48699b04a074d987424abd345276f4065fe91a7`):
only `results/exploratory/fbr_followup/E6/` (4 files: validation 113 rows, both tests 119 rows; metric
names equal to the other arms') is committed. The zip also holds the other seven label folders and
`F1_rebuild_check_notebook_C.txt`: all 29 files are byte for byte the committed blobs, so none is
committed again. Its rebuild check (`rebuild_check.txt`,
`c1f417ef9728e20526f5026cfb382d894e891c1563b2ee94722487b55c232690`) is committed as
`results/exploratory/fbr_followup/F8_rebuild_check_E6.txt`: E6 B2, 10 units, `parameters_after`
2,983,853,056, equal to the committed count, exit 0.

- `training.json`: recipe `sampling_only`, margin coefficient 0; 157 updates, 153 effective; skipped
  [1, 35, 47, 92], retried [1]. Update 1 overflowed for the loss scale alone, failed its 3 retries
  (scale 65536 to 4096) and was skipped, under the clarification of 2026-12-15; 35, 47 and 92 are the
  known non-finite ordinary losses. The same pattern as the crashed first run. Reload check ok (adapter,
  681 probes, largest margin difference 0.0).
- `DATASET OK stamir/fbrf-e6-seed0` (11 files), `SHARE OK` with soheiljafarifard and alexbd79.
- **F4-F9 are all done.** Notebook A's `SUMMARY` block and E7U's `rebuild_check.txt` were still
  open; they are committed below.

**Notebook A's records (Amir; received and committed 2026-12-18, unchanged).** Both are records
only: no analysis reads them.

| File received | SHA-256 | Committed as |
|---|---|---|
| `chain_summary-A.txt` | `c091ded974d8d9de434916afebaec283a72ae55387ebe3afcfed3474838cd8c3` | `results/exploratory/fbr_followup/notebook_A_chain_summary.txt` |
| `rebuild_check-A.txt` | `8ee7e9507616ee553033caca81c1e379f34030399346d0bb239fd4cd321fb6df` | `results/exploratory/fbr_followup/F1_rebuild_check_notebook_A.txt` |

- **Summary (4 lines):** `F4 (e5-taylor): exit 0; fbrf-e5-taylor-seed0: DATASET OK`,
  `F5 (e7): exit 0; fbrf-e7-seed0: DATASET OK`, `rebuild check E7U: ok (exit 0)`,
  `F9 (e7u): exit 0; fbrf-e7u-seed0: DATASET OK`.
- **E7U's rebuild check** (its log is dated 2026-12-13): E7U B2, 957 units, `parameters_after`
  3,002,007,552, equal to the committed count, 36 layers checked, exit 0.
- Neither file names the commit the notebook cloned; the zips of F4, F5 and F9 (table above) are
  the record of the run.
- **F1 is complete** (E5R and E6 in notebook C, E6 again before F8, E7U in notebook A), and **F1 and
  F4-F9 are fully recorded.**
