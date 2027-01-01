# Status

**Last updated:** 2027-01-01, iteration 156 (interactive run mode)
**Overall:** IN PROGRESS (not `DONE`)
**Current stage:** S07 done: **the pre-registration is frozen** (2026-11-08, Soheil and Amir, commit `18f1b47`); every change now needs a dated amendment. RC-B0 done 2026-11-11 (B1 / B2 / B3 = 6,786,040,422.4 / 5,953,608,908.8 / 5,121,177,395.2 bytes). Amendment of 2026-11-20 (exploratory additions A, B, C, fixed before any test-split result of a pruned arm; `docs/decisions/exploratory_additions_2026-11-20.md`): built: A and B (`scripts/exploratory_analysis.py`, card RC-EX1), the mask-audit margins (`scripts/save_outcomes.py` for earlier runs), E3 `awq_w4` (GPTQModel 7.6.0's AWQ, `AwqTorchLinear`; checked on CPU). Next: the AWQ smoke and scale check, then its run; the outcome completions; session 5's resume. Now (2026-11-20): RC-G2's five B2 runs and the 30-group check are committed; Gate 2 read (`docs/results/GATE2.md`): comparator E5 magnitude, and E7 ranks below it, so **the futility rule stopped the main tier after seed 0** (no seed-1/2 runs; seed 0 exploratory; article shape B by Gate 2); next the seed-0 B2 test evaluations (RC-E5, RC-E6, RC-E7 set `ready` for seed 0), RC-G2 session 5's resume (E5R's `removal.json` still to come), then the seed-0 rest (schedule phase B). Before (2026-11-19): E5 magnitude's and E5R's stage-05 files are committed (E5R's `removal.json` still to come; its resume waits for it); RC-G2 sessions 2 and 4 run at 3aa4ecb as full runs; next the session-1 resume (E5 magnitude 06-07, E5 activation in full) and, with E5R's `removal.json`, session 5's. Before (2026-11-18): the pruned-model load ran out of GPU memory in stage 06 (RC-G2 session 5 at 5aa8c69); fixed (the surgery frees what it replaces, the weights stream one tensor at a time); first the full-size stage-06 check on the saved E5R model, then commit each session's `results_to_commit/` and run the four resume sessions (saved first arms do 06 and 07 only; E5 activation, E6, E7:check and E7U run in full; RC-G2 section 3). Before (2026-11-17, amendment: the pruning design is locked: E5 removes the same k MLP channel groups from every unprotected layer, E5R and E7U added as exploratory arms at B2, E7 unchanged; `docs/decisions/pruning_design_2026-11-17.md`): the stage-05 smoke of E5 magnitude, E5R and E7U, then RC-G2 sessions 1, 2 and 4 at the same time on three accounts and session 5 (E5R, E7U) on any; the offline replay estimates k = 29 of 86 at B2 (`results/replay/`); session 1's first runs superseded (`results/superseded/`, the original pre-registered E5); RC-E9 done (benchmark re-measured: 7.35 GB); RC-E3 seed 0 done; kernel kept; the non-finite recovery steps to check on CPU; `ready` (2026-11-14): RC-E3 seed 0 (Amir, full rerun after the Hessian fix), RC-E9 (resume from attempt 3's quantized hand-off) then RC-E4 seed 0 (account 3); agent code still to come: the `external_test` split (E10's 4-bit run, `E10Q` / RC-E10Q, and its two comparisons written 2026-11-14; RC-E10Q waits for RC-SMOKE).
**Article shape:** not yet known (decided by Gate 2 and H3; see `docs/FINAL_GOAL.md`)

## Next agent action

**Now (2027-01-01, iteration 156).** **The last corrections of the paper and the README are in**, and `.gitattributes` keeps the paper's line
endings. **Waiting for:** Soheil's merge of `research-loop` into `main` (no conflicts). RC-T1's dry run and rental are separate.

**Before (2026-12-31, iteration 155).** **The corrected paper and the new README are in** (`paper/tmlr/`, `README.md`, `docs/assets/`); the old
README's record of the design is `docs/study_design.md`. **Waiting for:** the research lead's answer on the remarks about both, then Soheil's
merge into `main` (no conflicts). RC-T1's dry run and rental are separate.

**Before (2026-12-31, iteration 154).** **The paper reports the post hoc analyses A, B and D** and has its new title (`paper/tmlr/`). It was read
against the repository; the list of remarks went to the research lead and the text was not edited. **Waiting for:** the research lead's answer
on that list. RC-T1's dry run and rental are separate.

**Before (2026-12-31, iteration 153).** **C2 is done and its output committed** (analyses A, B and D: `recipe`, `seeds`, `refit`), so every run
and analysis of the post hoc additions is in. **Waiting for:** the research lead's new version of the paper with these results;
`paper/tmlr/` is not edited until then. RC-T1's dry run and rental are separate.

**Before (2026-12-30, iteration 152).** **Analysis D is recorded and coded** (`refit`: a threshold set on some of the new images; pre-registration
section 10, amendment of 2026-12-30; post hoc, exploratory). It was not run on real outcomes. **Next: notebook C2** (CPU, Soheil's account, 43
datasets), which runs the analyses of A, B and D. **Waiting for:** the research lead's answer on D's eight readings, before C2. Account 3 is
Soheil's own (correction of 2026-12-30) and gets no new run. RC-T1's dry run and rental are separate.

**Before (2026-12-30, iteration 151).** **P3 is done and its rows committed**, so every GPU run of the post hoc additions A and B is in.
**Left of them:** notebook C2 (CPU, Soheil's account), the analyses of A and B. RC-T1's dry run and rental are separate.

**Before (2026-12-29, iteration 150).** **Q, P1 and P2 are done and their rows committed** (post hoc additions A, and B on the internal
tests): 12 of 12 models. **Can start: P3** (E3 `w8` and `w4`, seeds 1 and 2, on PolypGen; Soheil's account); then C2, once P3's rows are
committed. The paper in `paper/tmlr/` is the newer copy (Figure 1 redrawn). RC-T1's dry run and rental are separate.

**Before (2026-12-27, iteration 149).** **C1 is done and committed** (post hoc addition C). **The paper is `paper/tmlr/`**, built by its own
two scripts from the committed results; the first draft is in `paper/old/`. The author lists name Soheil Jafarifard Bidgoli and
Amirhossein Hosseini. **Can start or running:** Q, P1 and P2; then P3 after Q, and C2 after all GPU rows are committed. RC-T1's dry run
and rental are separate.

**Before (2026-12-27, iteration 148).** **Everything the post hoc additions waited for is confirmed:** Soheil and Amir, the exception
to item 5 of the amendment of 2026-12-13; the research lead, the entry's readings 1 to 9. **Can start:** Q (B, account 3), P1 and P2
(A, Soheil's account), C1 (C, CPU), by `docs/runs/SESSIONS_2026-12-27_post_hoc.md`. **Then:** P3 after Q, and C2 after all GPU rows are
committed. RC-T1's dry run and rental are separate.

**Before (2026-12-27, iteration 147).** **Three post hoc additions, decided after the results were seen** (pre-registration section 10,
amendment of 2026-12-27; exploratory, no verdict changes): the follow-up models on PolypGen (A), E3 `w8` and `w4` at seeds 1 and 2
(B), and the analysis "cautious or blind" (C). The code and the cells are ready (`docs/runs/SESSIONS_2026-12-27_post_hoc.md`).
**Can start:** P1, P2 (A, Soheil's account, GPU) and C1 (C, CPU). **Waiting for:** Soheil's confirmation of the exception to item 5 of
the amendment of 2026-12-13, before Q (B, account 3) and P3; the research lead's confirmation of the entry's nine readings; and, as
before, RC-T1's dry run and rental.

**Before (2026-12-27, iteration 146).** **The research lead's blinding has ended** (decisions log, 2026-12-27), and **RC-T1 is
`ready`**: one rented NVIDIA L4, fp16, 15 models, with a guide for the whole way (`docs/runs/RC-T1_final_timing.md`). The
committed seed-0 values of every arm are on one page, `docs/results/SEED0_VALUES.md`. **Waiting for:** Soheil's free dry run on
Kaggle (RC-T1 section 3), then the rented run; the research lead's plan for the results section.

**Before (2026-12-27, iteration 145).** **The analysis is complete and frozen** at the tag `analysis-freeze-2026-12-27`
(set on this iteration's last commit once CI is green). H1 reads `exploratory`, like H2 and H3 (pre-registration section 10,
note of 2026-12-27). From the tag on, a change to an analysis, a metric, a threshold, a table definition or a verdict rule
needs a dated entry that says it was made after the results were seen; the cells waiting for RC-T1 are the stated exception.
**Waiting for:** the authors' decision to end the research lead's blinding; for RC-T1, the GPU, the precision and the open
points of its section 2.

**Before (2026-12-27, iteration 144).** **RC-C1, RC-FU1 and RC-EX1 are done and committed**, and the summaries, tables,
`numbers.tex`, `VERDICTS.md` and figures are rebuilt from all rows. **The analysis is not frozen yet:** H1 still reads
`pending` on both tests, because the verdict code has no branch for H1 after the futility stop (RC-C1 section 6; decisions
log, 2026-12-27). **Waiting for:** the authors' decision on H1; then the completeness check again, the tag
`analysis-freeze-2026-12-27`, and the authors' decision to end the research lead's blinding. RC-T1 (final timing) is
`blocked`: T5 and the peak memory of the E9 table are empty until it has run.

**Before (2026-12-27, iteration 143).** **Notebook A waits for three datasets**: Amir's `e5r-b2-test-outcomes` and
`e7u-b2-test-outcomes` (cell X3c), and `alexbd79/ex1-passes-acc3-b2b` (PC2), which was never saved: both saves failed without
Secrets, and it is being recovered from `alexbd79/notebook0c08deaf28/6`. The cell does not check for the last one. A clean
sharing check comes first (`docs/runs/SESSIONS_2026-12-25_analyses.md`, sections 1 to 3).

**Before (2026-12-25, iteration 142).** **Notebook B is done and committed**: the PolypGen comparisons, with and without
C4, and the exploratory metrics per centre (RC-X2S section 6); the summaries are rebuilt. **Notebook A is next** (RC-C1,
RC-FU1, RC-EX1; `docs/runs/SESSIONS_2026-12-25_analyses.md`, section 3). It waits for Amir's `e5r-b2-test-outcomes` and
`e7u-b2-test-outcomes` (cell X3c) and for a clean sharing check (section 2). Then the summaries are rebuilt once more.

**Before (2026-12-25, iteration 141).** **RC-C1's last three datasets exist** (cell X3d). **Notebook B can run now**: the
PolypGen comparisons and the exploratory metrics per centre (`docs/runs/SESSIONS_2026-12-25_analyses.md`, section 4; not
pre-registered, pre-registration section 10, note of 2026-12-25). **Notebook A waits for** Amir's `e5r-b2-test-outcomes`
and `e7u-b2-test-outcomes` (cell X3c) and for a clean sharing check; it runs once and starts nothing until all is
attached. The sharing check's false gaps are fixed: Soheil runs section 2 again. PS3 is settled.

**Before (2026-12-25, iteration 140).** **All 28 models are scored on PolypGen** (RC-X2S section 6); its comparison step is
next and can run now (`docs/runs/SESSIONS_2026-12-25_analyses.md`, notebook B, CPU). T6 shows the main table's four metrics
at seed 0. **RC-C1 waits for three datasets**: the B2 test outcomes of E5 magnitude and activation (Soheil), E5 Taylor and
E6 (account 3), by cell X3d; then notebook A runs RC-C1, RC-FU1 and RC-EX1. **Waiting for:** those three; the sharing
check (same page, section 2); notebook B; X3c (E5R, E7U) and PS3-save, which RC-C1 does not read; the research lead:
whether PolypGen values per centre are wanted (no step writes them).

**Before (2026-12-25, iteration 139).** **Fourteen of the 28 models are scored on PolypGen: all of Soheil's.** `E1-s0`
ran as a top-up; its adapter's address is `soheiljafarifard/1-seed0-adapter` (its title says `e1-seed0-adapter`), now
corrected on every page. The 14 sessions' environment files are committed as `environment_external_<model>.json`.
Every primary row and its interval is there for all 14. Everything the paper reads is E2 seed 0's; the seeds' mean is in
`by_arm.csv` only. **Waiting for:** Amir: A1 to A5 as three notebooks (A1 + A2, A3 + A4, A5; account 3's datasets
are shared); PS3-save's output; the research lead: `external.tex` (T6) looks for metrics named `external:*`, which
no code writes, so it stays empty.

**Before (2026-12-24, iteration 138).** **Thirteen of the 28 models are scored on PolypGen.** Soheil's S2, S3 and S5
are done, and S4 but for `E1-s0`, whose adapter the cell did not find attached: session S4b, one model
(`docs/runs/SESSIONS_2026-12-23_polypgen_scoring.md`). The twelve models' files are committed unchanged (`7becc16`)
and the summaries rebuilt (`ae775e2`). **Waiting for:** Soheil: S4b; Amir: A1 to A5; account 3's seven model
datasets shared with `stamir` (before A2 to A5); PS3-save's output (completion page, section 3); the research lead:
whether the sessions' `environment.json` is committed.

**Before (2026-12-23, iteration 137).** **S1 of the PolypGen scoring passed; S2 to S5 (Soheil) and A1 to A5
(Amir) are ready** (`docs/runs/SESSIONS_2026-12-23_polypgen_scoring.md`). S1's results and the release digest
are committed (`7ad0053`), the digest and the counts after the drop are in RC-X2S section 6, and the times are
corrected from S1: 19.5 h for Soheil's account, S1 included, and 23.4 h for Amir's. PS3 (E4's decoded test
answers) ran on account 3, but its dataset exists already: cell PS3-save (completion page, section 3)
compares the two. **Waiting for:** the nine sessions; account 3's seven model datasets shared with `stamir`
(before A2 to A5); PS3-save's output.

**Before (2026-12-23, iteration 136).** **S1 of the PolypGen scoring is ready to run** (Soheil's account, model
`E2-s0`; `docs/runs/SESSIONS_2026-12-23_polypgen_scoring.md`). Amir's packed cell is recorded in RC-X2, its
restore is a tested command, RC-X2S is `ready`. **Order:** S1 alone; its release digest committed
(`results/data/polypgen_release_tree.json`) and recorded in RC-X2S; the times corrected; then the other nine
sessions. **Waiting for:** Soheil: S1; account 3's seven model datasets shared with `stamir` (before
A2 to A5).

**Before (2026-12-23, iteration 135).** **Go for the PolypGen scoring, 2026-12-22:** "decided by Soheil and Amir from the freeze's counts (small positives
1,435 overall, 798 without C4), before any model was scored".
The research lead's answers are recorded: images near our training images in dHash alone are reported and
never stop the first session; `038b210`'s receipt is confirmed (pre-registration section 10, note of
2026-12-23). RC-X2S is `blocked` only on Amir's `PolypGen_Packed_Cell.txt`: check it, add it to RC-X2 as the
cell as run, and make its restore a tested script. **Waiting for:** that file; Soheil: account 3's
seven model datasets shared with `stamir` (before Amir's sessions).

**Before (2026-12-23, iteration 134).** PolypGen's preparation is finished: the external drop list (19
images) and the runs of 2026-12-22 are committed (`c7fb4d5`), with the facts for the paper and the data
card. The scoring is prepared: `scripts/polypgen.py scoring-checks` (counts only, before the first
model), `scripts/check_sharing.py` (reads only) and the ten sessions
(`docs/runs/SESSIONS_2026-12-23_polypgen_scoring.md`). RC-X2S stays `blocked`. **Waiting for:** the team's
go with its date; Amir's `PolypGen_Packed_Cell.txt` (then the restore becomes tested code here); the
research lead: what a non-zero count near our training images means, and the receipt that replaced
decision 1 of 2026-12-20; account 3: its seven model datasets shared with `stamir`.

**Before (2026-12-20, iteration 133).** The research lead answered (c) and (d) and accepted the
code's other choices (recorded under the amendment of 2026-12-18, before the freeze): a centre only
from an exact uppercase token `C1` to `C6` set off by `_`, `-`, `.`, `/` or a name's ends; coded
(`centre_tokens`, `sequence_tokens`). The freeze no longer waits on the centres' rule. **Waiting
for:** Amir reruns the download cell as it stands.

**Before (2026-12-20, iteration 132).** Amir's second download stopped at the layout (exit 6; it ran
with an inline patch that is not adopted). The run note and two readings (images without a mask:
excluded and counted, a stop above 0.5 %; sequence centres from the release's own files where every
source agrees) are recorded before the freeze; then coded: the concatenated copies checked and
read as second copies, the 0.5 % rule, the files in mask folders counted, the release-internal
centres. The cell is unchanged. **Waiting for:** Amir reruns the download cell as it stands, in a
new private notebook; on a failure he sends the lines and waits.

**Before (2026-12-20, iteration 131).** Amir's first download (`stamir/mip-final1`, at `3c7b665`)
passed access, entity, size, MD5 and disk, then stopped (exit 5, nothing saved): the v3 archive
holds one inner archive. Fixed in `polypgen_download.py`'s `extract()` (one inner zip extracted with
the outer one's checks, then deleted; a third level, two inner archives or a non-zip stop; the inner
archive's name, size, CRC-32 and file count in `release.json`); run note in RC-X2 section 6. The
cell is unchanged. **Waiting for:** Amir reruns the download cell in a new private notebook.

**Before (2026-12-20, iteration 130).** PolypGen permission received and recorded alone (Soheil's
record, RC-X2 section 6): a private copy on Kaggle visible to Soheil and Amir only; the hold is
lifted, the method unchanged. `save_dataset.py` refuses PolypGen data with any share list but
`soheiljafarifard` (and outcomes beyond the authors); RC-X2's three cells are ready (download saves
`polypgen-raw`, Amir's). Holm: a not-estimable p-value enters as 1 (decided); a verdict needing a
not-estimable value reads "not estimable: <reason>" (coded). RC-X2S section 2a: the scoring plan so
far. **Order:** Amir runs the download, then the freeze; **stop** at the small-polyp count (overall
and without C4); the team decides; then the vision scan, then the scoring. **Waiting for others:**
Amir: the download cell; the owners: the sharing gaps of RC-X2S section 2a; RC-FU1 waits for every
`fbrf-*` dataset shared with Soheil; the X3d and X3c lines.

**Before (2026-12-19, iteration 129).** The readings of the amendment on undefined draws are recorded
as confirmed (`9337072`, pushed alone): reduced draws counted beside the macro intervals, the rule
extended to the bootstrap p-values; both coded. RC-FU1's card changed first (`45bbbe9`): the audit
in its own bootstrap as RC-C1's, a per-split stop on different probes, the script's exit code
kept; coded. PS3 runs on account 3. **Waiting for others:** RC-FU1 waits until every `fbrf-*`
dataset is shared with Soheil; Soheil and account 3: the notebook versions for X3d (`E5MA`, `E5T`,
`E6`) and X3c (`E7U`, `E5R`); the research lead: Holm with a not-estimable p-value (open).

**Before (2026-12-19, iteration 128).** E4's evaluation is committed unchanged (`d747dac`; dataset
`alexbd79/e4-seed0-outcomes`), PS3 moved to account 3. The amendment of 2026-12-18 on undefined
bootstrap draws is committed alone (`9fe2bf5`) and coded for every interval (`*_intervals.json`
beside each rows file and `comparison.csv`; no committed row changes). RC-FU1's paired intervals
are specified (`cbceffa`) and coded (`--outcomes`; ready, not run). Summaries rebuilt with E4.
Amir's `stamir/e7-b2-test-outcomes` and `stamir/e9-seed0-outcomes` are made; check lines pending.
**Waiting for others:** the research lead: readings (a)-(f) of the amendment on undefined draws;
RC-FU1's CPU cell; Soheil and account 3: the RC-E5 and RC-E6 B2 test datasets; account 3: PS3;
Amir: the check lines of X3d E7 and E9.

**Before (2026-12-18, iteration 127).** Notebook A's records are committed (F1 and F4-F9 fully
recorded); the readings of the amendment of 2026-12-18 are confirmed into the entry (pushed alone).
The comparison step names what a subset cannot estimate (`not_estimable` in `choices.json`).
The follow-up's analysis is card RC-FU1 (CPU, committed rows; specified before the code, `a14d99d`;
ready, not run). E9's outcome files (14 arrays, no margins) pass X3d's E9 branch; RC-EX1 section 2b
lists every arm's arrays; an arm without margins is "not checked" in the non-finite sensitivity.
**Waiting for others:** Amir: X3d `E7` now, then `E9` (the version of 2026-11-15 18:46, `74104b4`),
the mail to PolypGen's authors and the signed-in Synapse page; anyone: RC-FU1's CPU cell, when the
research lead says so; Soheil: `e4-seed0-quantized`, then E4's evaluation and PS3.

**Before (2026-12-17, iteration 126).** The amendment of 2026-12-18 (PolypGen's sequences) is
committed alone, then the loader, the freeze and the comparisons that follow it; PolypGen on hold.

**Before (2026-12-17, iteration 125).** Round 2 (E7 B2 and E5 magnitude B2, seeds 1 and 2) and E4's
training session are committed unchanged. RC-C1 waits for six named items (its card, section 2a): the
seed-0 B2 test outcomes of E7, E5 (three criteria) and E6, E4's evaluation, and access to account 3's
two new datasets. Recovery cell X3d (completion page) covers E7, E9, E5 and E6; X3c is current.
**Now (2026-12-17, iteration 126).** The amendment of 2026-12-18 (PolypGen's sequences: the authors'
map, else unknown centre; one cluster per sequence folder) is committed alone, then the loader, the
freeze and the comparisons that follow it. **PolypGen is on hold:** no download on Kaggle until the
release's authors answer; if they say no, RC-X2 section 3d has the two options (Soheil's and Amir's
choice). E7 B2 seed 1's dagger confirmed; E4's removed row accepted.
**Waiting for others:** Amir: the mail to PolypGen's authors (its date in RC-X2, section 6), the
signed-in Synapse page, X3d for `E7` (`stamir/e7-b2`, the version of 2026-11-22) then `E9`
(`stamir/rc-e9/2`, else `/1`), notebook A's `SUMMARY` and E7U's `rebuild_check.txt` (F8 is committed:
F4-F9 all done); Soheil: `e4-seed0-quantized` (RC-E4, section
7), then E4's evaluation and PS3; the owners: the other B2 test-outcome datasets (X3d only where
one is gone).

**Before (2026-12-17, iteration 124).** The paper's tables are seed 0 again in every row (item 1 of
the amendment applied); the 3-seed rows wait for RC-C1 in their own table. E4 trained all 625
updates, then failed at `import gptqmodel` (tokenicer unpinned; pinned now, and tried before step
1 of every quantization card): its evaluation runs alone from `e4-seed0-quantized`. PolypGen part
A's download cell is written (RC-X2, section 3b); the freeze and the vision scan follow it
(section 3c), and everything stops after the freeze until the team has read the number of small
polyps. **Who runs what** (amendment page, section 7): Soheil: the rerun's model (by hand), E4's
evaluation then PS3, round 2 seed 1; account 3: round 2 seed 2; Amir: RC-X2 steps 1-3 and the
download cell, F8. Waiting for: the failed E4 session's zip (its training rows, committed before
the evaluation-only run) and the skipped-update printout (RC-E4, section 8); Amir's folder
structure; the research lead on PolypGen v3; notebook A's E7U rebuild check and summary.

**Before (2026-12-15, iteration 123).** Round 1 of the amendment committed unchanged (SHA-256
checked, row counts only): E2 seeds 1 and 2 (their tests, run reports and calibration lists:
seed 1 130 checked / 2 replaced, seed 2 129 / 1), and the E5 activation B3 rerun's folder only
(`results/exploratory/rerun/`; IDENTICAL: 77 validation rows, every probe row of the committed
file, largest difference 0, `removal.json` identical). Its dataset was not saved: Kaggle answered
401 to the dataset-status call after a working login (fixed; by-hand save cell on the amendment
page, section 6). The follow-up's F4, F5, F9 (notebook A) and F6, F7 (notebook C) committed (own
label folders; the shared `E2/` and `E5_activation/` files byte-identical); F1 of notebook C
(E5R, E6) passed. F8 (E6) crashed at the save after training (`_group_size` read E6's None;
fixed with tests for every arm's post-training path) and runs again alone. Summaries regenerated
(identical on both pandas versions): E2's rows are now three-seed rows, the main table's
reference row with them. Next: round 2 (E7 B2 and E5 magnitude B2, seeds 1 and 2), F8 alone, the
rerun's by-hand save, notebook A's E7U rebuild check and summary block; still open for RC-C1 and
RC-EX1 as the completion page's section 1 lists (E4's final session, X3c, the five B2
test-outcome datasets, E9's outcomes, sharing), and RC-C1 waits for round 2 (an arm with two
seeds stops it).

**Before (2026-12-14, iteration 122).** Amendment of 2026-12-14 (Soheil and Amir), recorded
before any PolypGen file and any RC-X2S run: on PolypGen the probe pass covers every image; the
image-reliance passes and the mask audit run on a fixed subset of at most 1,000 images (drawn
at freeze time, stratified by centre and label, frozen with the set). The lead said yes to the
committed hashed non-finite list and to no free-text suites. The cap's code is written
(synthetic tests): the freeze draws and records the subset, each scoring run checks it, the
reliance passes and the audit score it only, and `reliance_subset_images` reports its size.
Time per model: t x (N + 3 S + 3 P_S) + load time. Next: the round-1 zips when they arrive
(then confirm round 2's plans build), and RC-X2 part A.

**Before (2026-12-13, iteration 121).** PolypGen part B is written, with synthetic tests only:
the frozen set (`scripts/polypgen.py freeze`, a committed digest), the split `external_test`
(polyp; clinical, small findings, image reliance, calibration; sequence clusters), its own
non-finite list, the comparisons with and without C4, the per-test and combined verdicts, and
the scoring card RC-X2S (the 28 models of item 3, one per session; `blocked` until RC-X2 part
A, the freeze and the vision scan are committed). Time per model: T(N, P) = t x (4N + 3P) +
load time (t per probe on a T4: 0.414 s for the 3B student, 0.584 s for the base teacher;
not measured for the 2B or the quantized models). Waiting for: the round-1 zips (then
confirm round 2's plans build), the lead's yes on the part B items marked (lead), and RC-X2
part A.

**Before (2026-12-13, iteration 120).** The research lead reviewed 038aa96 and 7a0da64; round 1
of the amendment's notebooks runs (E2 seeds 1 and 2, the E5 activation B3 rerun). The
yardstick of item 12.6 is fixed (pre-registration section 10, before any seed-1 or seed-2
outcome existed): per test and metric the range of E7 at B2's three seed values (drop gap: E7
seed k against E2 seed k); a seed-0 difference is within noise below it; descriptive, no test
or p-value. Round 2 waits for the round-1 zips and their calibration lists. Next: PolypGen part
B and its scoring card (synthetic tests only).

**Before (2026-12-13, iteration 119).** The amendment's code and cells are committed; nothing
runs before the lead's review. The cards read the committed amendment file: RC-E2 seeds 1 and 2
(their own tests and calibration lists), RC-E7 B2 and RC-E5 magnitude B2 seeds 1 and 2, the E5
activation B3 seed-0 rerun with its reproduction check (`scripts/h2_rerun_check.py`; committed
rows never change). RC-C1 writes, after the futility stop, exploratory `_3seed` rows, seed means
and SDs, and the yardstick (`spread:` rows of E7 at B2, `within_noise:` beside each seed-0
`diff:` row; fixed by the lead in iteration 120). Four notebooks in two rounds:
`docs/runs/SESSIONS_2026-12-13_amendment.md` (round-1 calibration lists committed before round
2). Pending: PolypGen part B (RC-X2 section 7) and its scoring card.

**Before (2026-12-13, iteration 118).** The amendment of 2026-12-13 is recorded (pre-registration
section 10; `docs/decisions/seed_noise_h2_external_2026-12-13.md`): seeds 1 and 2 of E2, E7 B2
and E5 magnitude B2 for the seed-noise yardstick (exploratory; the futility stop stands), E5
activation B3 seed 0 rerun with its model saved (H2's arm on the external test), 28 models on
PolypGen. Code and cells follow in the next commits; nothing runs before the lead's review.

**Before (2026-12-11, iteration 117).** Records only: dataset names of E8 (`stamir/e8-b1-seed0`,
`-b2-`, `-b3-`), notebook A's passes, PA1-PA3 (every pass exit 0), PC1-PC3; RC-C1's arm list
names `stamir/e8-b2-seed0`. What RC-C1 and RC-EX1 still lack (besides E4, F4-F9, X3c): the
names of the B2 test-outcome datasets of E5 x 3, E6 and E7, E9's outcomes (RC-E9's outputs dataset: name
and existence unconfirmed), and
sharing with Soheil of the datasets listed in the completion page's section 1.

**Before (2026-12-09, iteration 116).** Committed unchanged (SHA-256 checked; row counts only): E8 at
B1 and B3 (Amir, notebook A; all steps ok; pass criteria met; peaks far under the targets),
notebook S's F2 and F3 (validation 113 rows each; F3 reproduces the pilot's sampling-only run),
E4 T2's report (resumed at 113, paused after 396; final session running). E10Q against E8: E8 at
B3, by the rule (nearest measured peak). Summaries regenerated (identical on both pandas
versions). PC3 done. The rebuild check stays on the CPU. Waiting for: `e8-b2-seed0`'s exact name,
PA2 and notebook A's summary, PC1 / PC2 / E8 passes `DATASET` lines, E4's final session,
notebooks A and C (F4-F9), X3c.

**Before (2026-12-09, iteration 115).** The research lead's three chained notebooks for F2-F9
reviewed (completion page, section 7): the guard against a second evaluation, the model and
scratch folders and the rebuild check's arguments are right; changed: the rebuild check (F1,
folded in, on the CPU as section 15.3 records) inside its row, the row's hand-off removed with
its checkpoint root after `DATASET OK` (hard links: the disk), both input datasets required by
name; a chain is never run twice. The GPU for the check is offered to the research lead.
Notebook S may run as written.

**Before (2026-12-09, iteration 114).** Received and recorded (validation and exit codes only): F0
passed (training peak 12.17 GB of the T4, reload check passed; the Huber term logged, not added:
coefficient 0), so F2-F9 go ahead (F2 Soheil; F3-F5 Amir after his chained notebooks; F6
account 3; F7-F9 account 3 after F1); PS1 (validation E1, E2 110 rows each, largest difference 0;
`ex1-passes-soheil-a` saved); PC1 (validation E5 Taylor 113, E6 101, E7U 113, E5R 95 rows, largest
difference 0) and PC2 all exit 0, their datasets being re-saved (corrected 2026-12-27: PC2's re-save failed); PS2 (validation 114 rows,
largest difference 0; both test decodings exit 0). `e7-b1-seed0` and `e7-b3-seed0` complete
(verified in PS1). Waiting for: X3c, the PC1 / PC2 `DATASET` lines, F1, E4 T2, PC3, Amir's two
notebooks, F2-F9.

**Before (2026-12-08, iteration 113).** E5R's test outcomes: option (a) (research lead): cell X3c
(completion page) re-packs them from the section 3c notebook version's output, checks them with
`check_outcomes.py` and saves `e5r-b2-test-outcomes`; the same cell with two lines changed makes
`e7u-b2-test-outcomes`; (b) only if the version cannot be found. No record names the account that
ran section 3c. X1b saved (`e10-seed0-outcomes`), PS2's dataset saved (`ex1-passes-soheil-e10`).
Waiting for: the section 3c versions (Soheil), the `DATASET` line of `e7-b1-seed0`, the
`e7-b3-seed0` check, Amir's two notebooks, PS2's summary, F0, F1, T2.

**Before (2026-12-08, iteration 112).** The research lead's chained cells for Amir reviewed: notebook A
fixed (each row starts from the clone's committed results, so no row's results reach another's
zip; a hard stop before the 12 h); notebook B right. Both on the completion page, section 6, as
the chained option. Plan corrected: no `-s2b`; owners of the B2 pruned datasets; PC1 without
`e5r-b2-test-outcomes` (E5R's test outcomes: options listed, the lead decides); `e7-b1-seed0`
rebuilt by Soheil before notebook A and PS1; `e7-b3-seed0` to be checked. Waiting for: the
`DATASET` lines of `e7-b1-seed0` and X1b, Amir's two notebooks, PS2, F0, F1, T2.

**Before (2026-12-08, iteration 111).** E4 T2 failed before training (a resume hand-off attached
twice: the card copies it, the step refused the copy; a bug since 2026-10-16); fixed in
`bundles.attach_handoff` with tests (`tests/test_resume_attach.py`). T2 reruns on the fix as the
long session (`MEDCOMPRESS_STOP_AFTER_HOURS=9.5`, attach `e4-seed0-s1`, save `e4-seed0-s2`), then
a final session. X1b: check passed (92 rows each, largest difference 0), export verified; the
save is rerun with the Secrets on. Cell (3g) committed (native readout on validation; RC-EX1
card). Waiting for: PS2's summary, F0, F1, T2 and its `progress.json`, X1b's DATASET line.

**Before (2026-12-07, iteration 110).** abcfa39 and 6a11d3b accepted; the reload tolerance (0.05)
approved by the research lead. The ablation table and results text say A6 heads and channels
nearly repeats E7 at B2. Schedule (completion page): E8 B1 / B3 to Amir after PS2; F1 on account
3 now with (3g); Soheil: PS2 with T2, then F0, then T3 with `MEDCOMPRESS_STOP_AFTER_HOURS=9.5`.
Waiting for: PS2's summary, F0, F1, T2 and its `progress.json` (E4's skipped updates).

**Before (2026-12-07, iteration 109).** The FBR gate passed (validation only; all four runs pass
every item); sampling-only goes forward (FBR minus sampling-only on delta R [-30.2, -10.8]
points); the follow-up is confirmed with margin coefficient 0 (pre-registration section 10,
confirmation of 2026-12-07; decision file section 16). P7 (A5 logprob_drop B2), P10 (A6 heads
and channels B2) and E4 T1 (paused at update 113 of 625) committed unchanged, SHA-256 checked,
no test number read; no flag, no scale-only skip in P7 / P10; E4's corrected estimate about 19
more GPU h. The follow-up's code is written (decision file 16.4; reload tolerance 0.05, set by
the agent) and its cells are in `docs/runs/SESSIONS_2026-12-06_seed0_completion.md` section 5:
F0 (the E2 smoke, Soheil, first), F1 (the CPU rebuild check), then F2-F9 (about 28 GPU h). The
plan page is corrected (P7, P10, V-A, V-B off; E8 B1 / B3 decode in the same session after PS2).

**Before (2026-12-06, iteration 108).** Z1 (RC-E10Q, Amir) and P6b (A4 n256 B2, Amir) committed
unchanged, SHA-256 checked, no test number read; P6b inside the band, no flag; RC-A4 complete
for seed 0. E0 on RC-C1's list confirmed by the research lead. Every remaining seed-0 run, by
account, with cells: `docs/runs/SESSIONS_2026-12-06_seed0_completion.md` (X1b; E4 T2 onwards;
E8 B1 and B3; P7, P10; the RC-EX1 3b / 3e passes; FBR (v-a), (v-b); then RC-C1 and RC-EX1 on
CPU). Open: which files Z1's card check ran with (its report names b82fbf9; RC-E10Q card);
whether the not-yet-run sessions also decode their test answers (research lead).

**Before (2026-12-05, iteration 105).** P1 (A1 B2), P4 (A4 n32), P8 (A5 kl), G7 (E6 B1) and X1
(E10 test) committed unchanged, SHA-256 checked, no test number read. P8's benchmark peak is
34,120 bytes (0.0006 %) above target x 1.03: kept and flagged (dagger; the ablation table now
carries it too). Scale-only skips: P8 update 6, G7 updates 1 and 2 (addendum of 2026-12-05).
A5 kl removes only whole layers and KV groups, so it differs from E7 in unit types too (card,
methods). The FBR gate report carries the audit's sensitivity version (a6741a3); cell (v-a)
(Soheil) then (v-b) (account 3) next, the gate outputs to commit when they arrive. Still to
come: P6b (Amir); P7, P10, Z1 (account 3); E4 T1-T4 (Soheil; T2 on attaches only the previous
session's `e4-seed0-s<n-1>`); cell (3g)'s zip.
Z1 (RC-E10Q, 2026-12-05) stopped at the card's input check (E10's 2B adapter checked against
`base.yaml`); fixed 2026-12-06: the card checks each hand-off against its reading steps'
configs. Z1 reruns unchanged.
RC-C1 now stops before computing anything if any of its 28 arms (`comparison_arms.py`, card
section 2a) lacks seed-0 test outcomes; missing today: E4, E8 B1 and B3, E10Q, and E10's
hand-off (cell X1b, CPU: checks X1's test files against the committed rows, then re-packs them).

**Before (2026-12-03, iteration 104).** The final native parser is recorded (addition of 2026-12-02
to the note of 2026-11-25: the supported candidate rules plus `presence_of`; polyp-only presence
set, a limitation) and the readout unblocked; its first use, FBR cell (i)'s validation answers,
is RC-EX1 cell (3g) (CPU, account 3), which also reruns the check with the final parser. G5,
P5 and P6a (A4 n256 scores) committed; P6b next (scores reused). Cells retry the clone three times and stop
clearly. FBR pilot (cell (iv), four arms) committed: 154 of 157 updates effective in each. The
gate (cell (v-b), CPU) waits for the `fbr-pilot-*` datasets and the registered arms' validation
outcomes (cell (v-a); the old RC-G2 outputs are not searched); the second amendment is drafted for the
research lead and committed before the gate (second amendment of 2026-12-03, applies only if
the gate passes; registered outcomes from cell (v-a)). P9's accidental repeat run reproduced every quality metric
(recorded, not committed). Next: cell (3g)'s zip; the gate; P1 rerun; P6b; the remaining
phase-B runs.

**Before (2026-12-01, iteration 103).** G2, P2, P3, P9 committed (2026-11-30). RC-FBR cell (iii-b)
passed; the pilot (cell (iv), four notebooks) runs next. `save_dataset.py` reads Kaggle's 403 for
a new name correctly after a login check and accepts `KAGGLE_API_TOKEN`; the layout test again.
Waiting: the parser rerun (RC-EX1 cell 3f).

**Before (2026-11-29, iteration 102).** G8, Q1 committed; dagger in the appendix tables. Native
readout blocked until the final parser is recorded (presence-question check, RC-EX1 cell (3f),
next). E7 / E7U answer yes / no on every validation probe (exploratory note). Datasets saved by
the run (`--save-dataset`) and one results zip per run; the layout test per account first. FBR
cell (iii-b) next.

**Before (2026-11-28, iteration 101).** G1, G4, G6, G10 committed (phase B: G3, G9 earlier).
Note of 2026-11-28: the budget band is on the search footprint; three stage-07 peaks just above
target x 1.03 (at most 0.012 %) are kept and flagged. FBR fix accepted; RC-FBR cell (iii-b) runs
next, then the pilot.

**Before (2026-11-26, iteration 100).** FBR cell (iii) skipped updates 1-5 (the paired term
overflowed the loss scale). Fixed after the note of 2026-11-26 (scaling, scale-only retries,
causes logged, E2's non-finite probes replaced). Next: RC-FBR cell (iii-b), then the pilot
(cell (iv)) if it passes; no pilot before.

**Before (2026-11-25, iteration 99).** RC-R1 done. G3 and G9 done. FBR cell (ii) passed; E2 answers
in the dataset's style, so the plain answer's sign is not a yes/no answer for it (note of
2026-11-25: a native-format readout, built). Next: RC-EX1 cell (c) (the first complete CPU pass),
FBR cells (i) and (iii), the phase-B sessions. PolypGen waits for Amir's access.

0. Bug hunt requested by Soheil (iteration 35 onwards): evaluation and statistics fixed (split
   files, image-level bootstrap, bootstrap memory); training pool and teacher cache fixed
   (iteration 36). Pruning, budgets and efficiency next. Then quantization (S08).
1. Student: Qwen2.5-VL-3B (revision pinned), image side 672, micro-batch 1 x 16 without
   gradient checkpointing, G2 0.10, 90 GPU h per week (decisions of 2026-10-17, iteration 50).
   Shared data (RC-D1 bundle, `--data-root`), hand-offs between accounts (`--from`), the
   unattended runner (`scripts/run_card.py`, `notebooks/run_card.ipynb`), training resume and the
   timing of the first 100 teacher answers are in place. The work split and `docs/schedule.md` and
   `docs/team_setup.md` are written; the freeze list is in the inbox.
   2026-10-18 (iteration 51): the official split is by question, so all images are re-split
   by image (D02 amendment); the teacher gets our own LoRA (D01 amendment; rule 3; RC-TT0,
   RC-TT1); Gate 1 and the cache wait for RC-TT1.
   2026-10-18 (iteration 52): RC-D1 run 2's 4-bit groups missed adjacent frames, so the
   grouping has two stages (D02 amendment 2): dHash candidates within 12 bits, confirmed by a
   crop correlation whose threshold comes from the calibration step; a chaining guard; a final
   contact sheet.
   2026-10-19 (iteration 53): final values from the calibration (threshold 0.65, no join on
   the dHash alone, guard 10 %, the final sheet as the deciding check, an embedding fallback
   pre-registered); a T4 x2 hour counts once, so RC-TT1 trains on 38,000 examples; RC-TT1 uses
   the published adapter's target modules (which ones is printed at its start: the hub cannot
   be reached from here).
   2026-10-19 (iteration 54): run 3 not accepted (both measures missed copies); D02 amendment
   3: embeddings (proposal DINOv2-small, checked on the hub by RC-D1-embed), candidates, a
   stratified sample of about 300 pairs on score-free sheets, two raters, kappa and every
   rule's sensitivity and precision, the rule chosen by a rule fixed in advance, run 4 over all
   pairs, the strict test subset.
   2026-10-19 (iteration 55): RC-D1-embed ran (T4, 156 s of embedding per its counts file; 366,028 candidates; 298 pairs to
   label); DINOv2-small pinned at ed25f3a3..., apache-2.0. Recorded before any label: the
   top-up near the chosen threshold, the third member for disagreements (all pairs of a round
   below kappa 0.40), the unsure analysis, and rater blinding with committed SHA-256s.
   `results/data/near_duplicate_embed.csv` is not on the branch yet.
   2026-10-22 (iteration 56): both label files committed by SHA-256; D02 amendment 4 (two
   raters, no third member; kappa on pairs 11-298; primary truth both `same_scene`;
   either-rater and unsure readings reported only); `score-labels --no-third-member`; the
   counts file is now committed (69799ff; 156 s of embedding, not 143 s).
   2026-10-28 (iteration 57): RC-D1-label scored (kappa on pairs 11-290); run 4 (full:0.93)
   passed the automatic checks but failed the deciding check (same-scene pairs across splits:
   about 17, 4, 13 of 24 per band), so it is not accepted. D02 amendment 5 (post hoc):
   either-rater truth, a sweep of full:T OR crop >= 0.80 (T 0.92 to 0.84), `rule-sweep` and
   `prepare --rule`.
   2026-10-28 (iteration 58): the sweep stopped (only full:0.92:or_crop:0.80 within the guard,
   447 images or 6.9 %; its sheet about 12, 3, 1 of 24 same-scene pairs). D02 amendment 6
   (post hoc): keep its groups and split, then a held-out filter on val and test (cosine >= F,
   crop >= 0.70, or crop >= 0.50 within 4 bits), F swept from 0.90 to 0.80;
   `filter-sweep` and `prepare --heldout-filter`.
   2026-10-28 (iteration 59): both readings confirmed; the unfiltered test built (a second
   private test file, `evaluation.split=test_unfiltered`, scored by every test evaluation,
   `09_compare_arms.py --unfiltered`); the paper keeps the sensitivity analyses out of the
   primary tables, with their own macro names. The sweep's counts file is committed.
   2026-10-28 (iteration 60): D02 amendment 7 (post hoc). No F of the filter sweep was clean
   (about 3, 5-7, 4-6 same-examination pairs in band 1 at 0.90 / 0.88 / 0.86); F = 0.86, the
   lowest that keeps half of the test (512 of 968 images). The internal test is a
   "reduced-leakage" test; an external test from another centre (PolypGen and/or GastroVision)
   is co-primary; every model on four tests. At F = 0.86 the strict subset is the whole
   filtered test. RC-X2 planned (nothing downloaded). Next: run 4b with F 0.86 (RC-D1 section
   3e); RC-X2 part A (terms, centres, masks); the team's choices on the co-primary
   combination and the strict subset.
   2026-10-29 (iteration 61): RC-D1 run 4b done and accepted (`medcompress-data`,
   split_sha256 54dfa70a..., pinned and checked on every attach); RC-D1 done. The strict subset
   is dropped (100 % of the filtered test): three tests remain. RC-TT1 ready: verify and the
   pinned split first, the published targets before the model loads, saves every 81 updates
   to the version's output, `--stop-after-hours 11` for one clean resume (about 15 GPU hours
   in all, an estimate). Next: RC-TT1 (two sessions); RC-X2 part A; the co-primary
   combination; then pass 2 (label values,
   finding list, `max_new_tokens`); then RC-TT1's target printout and progress. RC-L1 needs code
   first (run identities, parent from config, cache extension, comparison rows); the A1/A2 reuse
   of E7's effects waits on the team (freeze list item 15).
   2026-10-31 (iteration 62): RC-TT1 done in two sessions (stopped at 1,698 of 2,375 after
   11.0 h, resumed; 15.17 h of training in all); adapter `e0-teacher-adapter`. Evaluation
   settings frozen before any model result (pre-registration section 11): findings polyp,
   ulcerative colitis, oesophagitis; no rare group (the rare analysis dropped); small-polyp
   quartiles from the committed summary; `max_new_tokens` computed from it by the D04 rule (46);
   mask findings `[polyp]`. PolypGen first for the external test (RC-X2). Secondary flip
   analysis against E0 (after Hooker et al.) in the comparison step. RC-E0a and RC-E0b ready.
   Next: RC-E0a, then RC-E0b; RC-X2 part A (PolypGen licence first); the co-primary
   combination; the negatives check (only images with an abnormality value are probed).
   2026-11-02 (iteration 63): RC-E0a done (gate1_pass = 1; validation: 681 probes = 227
   images x 3, macro balanced accuracy 0.803, specificity about 1.0, sensitivity 0.68 / 0.46 /
   0.70; lesion-mask effect 0.36, CI 0.27-0.47; 13 small polyps of 86). RC-E0b done (one
   session, 2.3 h projected; manifest d6ba0cb9..., pinned for every cache reader). Inputs are
   now found by their manifests (`scripts/find_inputs.py`; the runner does it itself). E2 checks
   rule 3 from the committed rows. Compression split by seed proposed (schedule section 7).
   Next: RC-E1 seed 0, then the E2 seeds; the freeze items; commit RC-E0b's metrics rows.
   2026-11-02: per-finding AUROC and "yes" rate added as a pre-registered secondary metric for
   every model (section 11 item 9); E0's come with its next evaluation (outcomes lost with the
   clone, 2026-11-04). Every cell now sets the path roots under /kaggle/working/.
   2026-11-08 (iteration 66): **E2 seed 0 done** (`results/E2/nobudget/seed0/`, RC-E2 section
   6, `docs/results/E2.md`): 27.2 s per update (4.72 h; 1.9 times E1), validation 0.53 h, peak
   12.66 GB; 16 skipped updates, adapter finite; plain macro balanced accuracy 0.553, at the
   operating point 0.836 (in-sample: fitted on validation). The hour estimates now use 27.2 s
   (schedule, RC-E2, RC-E4, RC-L1). Next: E2 seeds 1 and 2 on the fix commit (seed 1's owner
   open); the commit hash from the `e2-seed0-adapter` manifest into RC-E2 section 6; the
   skipped-step report (RC-E2 section 6b, CPU); E1's `op_*` rows (RC-E1 section 3c), then the
   E2-minus-E1 comparison at the operating point.
   2026-11-11 (iteration 74): **RC-B0 done** (Kaggle T4, commit 1320894): both peak readings
   7,618,471,936 bytes; decoder layers 5,549,543,424; targets B1 6,786,040,422.4, B2
   5,953,608,908.8, B3 5,121,177,395.2 bytes (RC-B0 section 6). RC-G2 ready with the 30-group
   check (`scripts/check_first_order.py`, a report; below 0.7 stop and ask); RC-E3 seed 0,
   RC-E4 seed 0, RC-E9 ready; RC-E10 step 1 ready. H2 flag: RC-Q0's `w8` peak (5.20 GB, an
   estimate) is nearest B3; once E3 `w8` seed 0's peak is committed, a B3 match needs the B3
   arm's seeds 1 and 2 (about 6 GPU h, conditional; the cards do not plan it yet).
   2026-11-09 (iteration 71): **the pre-registration is frozen** (2026-11-08, Soheil and Amir,
   commit `18f1b47`); the three agent decisions accepted; RC-B0 `ready`.
   2026-11-08 (iteration 70): **pre-freeze decisions** (pre-registration section 11 item 14):
   finding weights (cap 20; tiers action / follow_up / other), scoring method, recovery 157 x
   2,500, A3, reuse, headline, H2 confirmatory (E3 `w8` on 3 seeds), the co-primary rule,
   budgets as decoder-byte fractions on the T4, three secondary analyses, PolypGen loader and
   overlap check, E1 seed 1 final, Farzan left (two authors, three accounts, schedule
   rebalanced), E11 / E12 documented. Next: the freeze; then RC-B0, RC-G2; agent code still
   to come: the `external_test` split and E10's 4-bit run and comparisons.
   2026-11-08 (iteration 69): pre-freeze additions (Soheil and Amir, section 11 item 13): the
   D07 30-group check stays a report (no exact fallback; Molchanov et al. 2019); A1 at B2 gets
   3 seeds for the secondary comparison E7 vs A1 and re-weights E7's per-finding effects (code
   done); E10 (native 2B, exploratory) registered with RC-E10 and the tokenizer check;
   `docs/related_work.md`. Next for E10 (agent): its 4-bit run and comparisons.
   2026-11-08 (iteration 67): E1 seed 0's `op_*` rows committed (RC-E1 section 3c); seed 2's
   rescored locally from Amir's outcomes (iteration 68); seed 1's outputs were not kept (Soheil
   has asked Farzan). E2 seed 0 minus E1 seed 0 at the operating point in `docs/results/E2.md`
   (validation, in-sample). **Seed plan amended** (Soheil and Amir, pre-registration section 11
   item 12): 3 seeds only for E2, E7 at B2 and the comparator at B2; seed 0 for everything else
   (exploratory); never 2 seeds; the comparator by a 4-step ordering on validation seed 0;
   futility-only stopping. Code: `seed_plan.py`, `scripts/choose_comparator.py`, the comparison
   step, verdicts, cards, configs. Open for the team: H2 is exploratory as written (E3 `w8` is
   seed 0 only); owners of main-tier seed 1, RC-E9 and the E7 / E8 trend; the uneven loads.
2. Quantization stage (S08): code and run cards done (iterations 37-39). Pre-registration
   draft and freeze guard done (iteration 40). Pruning grid cards RC-E5 to RC-E8 done
   (iteration 41); ablation cards RC-A1 to RC-A6 done, A3 ranking and score reuse fixed
   (iteration 42); comparison step, RC-C1 and RC-R1 done (iteration 43); RC-T1, RC-X1 part A
   and the A4 curve done (iteration 44); appendix outputs done (iteration 45). Next: the paper
   text (S12) while the run cards wait; the EndoBench loader after RC-X1 part A.
3. D07 section 1 (how a unit is switched off while scored), the timing hardware and B1-B3 are
   asked later; none is needed before E2 exists.

Nothing heavy runs in the agent session: training, scoring and measurements are written as run
cards for the team (decision of 2026-10-12).

## Waiting on the team

| # | What | Who | Since |
|---|---|---|---|
| 1 | Review `research-loop` and open the pull request into `main` | Soheil | 2026-10-12 |
| 2 | Optional: full names for the copyright line in `LICENSE` and `CITATION.cff` | team | 2026-10-12 |
| 2b | CI on `main` is red (import error fixed on `research-loop` in a7ec704); merging `research-loop` into `main` turns it green | Soheil | 2026-10-12 |
| 4 | Each member confirms own access to Kvasir-VQA-x1 and Kvasir-SEG (inbox) | all | 2026-10-12 |
| 5 | Run **RC-D1-embed** (paste its printout; upload its output as ONE private dataset); label the about 300 pairs with a second rater (card RC-D1-label); run its scoring and commit the two results files; then RC-D1 **run 4**, share its data, commit `results/data/summary.csv`, attach the final contact sheet with what you see in each band; then RC-TT1 with run 4's shared data | Soheil, a second rater | 2026-10-19 |
| 7 | Tell Amir and Farzan that the staged selection was replaced by one student with checks (D05 amendment) | Soheil | 2026-10-12 |
| 8 | Confirm the fixed training pool (one pool from `seeds.data_split` for E1, E2, E4 and the recoveries; the teacher cache holds only that pool) | Soheil | 2026-10-12 |
| 10 | Answer the [team] items of the pre-registration draft (comparator rule, headline accuracy for H1/H4, finding thresholds, prevalence cut points, cap, tiers, training pool, A3 ranking, reuse of E7 for `A4:n128` and `A5:logprob_drop`, H2 matching, McNemar on the majority answer) | all | 2026-10-12 |
| 11 | Choose the rented timing GPU and the precision (`hardware.final_timing`, `hardware.precision`) | team | 2026-10-12 |
| 12 | Run RC-X1 part A: EndoBench terms, format and overlap (no GPU) | Farzan | 2026-10-12 |
| 13 | Approve the freeze list in the inbox (19 items with recommendations; the RC-D1 and RC-B0 items follow their runs) | Soheil, then Amir and Farzan | 2026-10-17 |
| 14 | Check on Kaggle: the session time limit; whether a stopped version keeps its output (a T4 x2 session counts once: measured 2026-10-19) | team | 2026-10-17 |
| 15 | Add Amir and Farzan as collaborators on GitHub (`research-loop`) and on each private Kaggle dataset (`docs/team_setup.md`) | Soheil | 2026-10-17 |

## Stages

| Stage | Title | Status | Blocker |
|---|---|---|---|
| S00 | Repository health and loop setup | done, pending PR merge | team review |
| S01 | Decisions | done (dataset-access confirmations pending) | - |
| S02 | CPU infrastructure | done | - |
| S03 | Data pipeline | done (RC-D1 run 4b, 2026-10-29; finding list frozen 2026-10-31) | - |
| S04 | Model wrappers and unit surgery | done (RC-M1 passed 2026-10-15) | - |
| S05 | Teacher: Gate 1, cache | done (RC-TT1 2026-10-31; RC-E0a and RC-E0b 2026-11-01) | - |
| S05b | Student checks (D05 amendment: one student) | RC-S0 done 2026-10-16: both pass G1; training size decided; student revision pinned; RC-S0b run 2 ready (image side) | RC-S0b, team GPU hours, G2; then the selection freeze |
| S06 | Students E1, E2, budget reference | RC-E1 done (3 seeds; `op_*` rows for seeds 0 and 2; seed 1's outputs not kept); RC-E2 seed 0 done 2026-11-08; seeds 1 and 2 after seed 0's futility check (seed plan, 2026-11-08) | RC-B0, the freeze, RC-G2, `choose_comparator.py`; then E2 seeds 1 (owner [team]) and 2 (Amir) |
| S07 | Pre-registration freeze | **frozen 2026-11-08** (Soheil and Amir, commit `18f1b47`); amendments only, dated (section 10) | - |
| S08 | Quantization E3, E4, E9 | RC-Q0 done 2026-10-15 (TorchLinear, versions pinned); RC-E3, RC-E4, RC-E9 blocked | S07 freeze, E2, RC-D1 |
| S09 | Pruning E5-E8, Gate 2 | code and run cards done (RC-G2, RC-E5 to RC-E8, all blocked) | D07 (scoring method, budgets), S07 freeze, E2 |
| S10 | Ablations A1-A6 | run cards done (RC-A1 to RC-A6, blocked); team: A3 ranking, E7 reuse | S09, S07 freeze |
| S11 | External test, timing, aggregation | code and cards done (comparison step, appendix; RC-R1, RC-C1, RC-T1, RC-X1 part A); waiting for results | S08-S10; RC-X1 part A for the EndoBench loader |
| S12 | Paper and release | not started | S11 (method/related work can start early) |

## Gates

| Gate | Status |
|---|---|
| Gate 1: teacher uses the image, damage visible | **passed** (RC-E0a, 2026-11-01: `gate1_pass` = 1); rule 3's quality part passed 2026-11-06 (E0 0.803 >= E1 seed 0 0.592 + 0.02) |
| Gate 2: E7 vs best of E5/E6 at B2 (validation) | not run (RC-G2, after the freeze; its rows also choose the comparator and apply the futility rule, seed plan of 2026-11-08) |
| Pre-registration freeze | **frozen 2026-11-08** at commit `18f1b47` by Soheil and Amir (section 11 items 1-14 before it; later changes as dated amendments, section 10) |
