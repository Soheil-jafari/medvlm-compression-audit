# Run card RC-C1: paired comparisons on the test split (evidence for H1-H4)

## 1. What and why

- Stage: S11
- Experiments: none trained; reads the per-probe test answers of the 28 arms of section 2a
  (E0, E2, every E3-E8 variant and budget, A1 at B2, E10, E10Q; seed 0, and the main tier's
  seeds where they exist).
- Purpose: compute the pre-registered paired comparisons (`scripts/09_compare_arms.py`), then
  the tables, figures and verdicts (`scripts/08_aggregate_results.py`).
- Status: `done` (2026-12-27, Kaggle CPU, commit `c19a212`; section 6). Every pass criterion is met since H1's label was
  corrected the same day (pre-registration section 10, note of 2026-12-27)

## 2. Requirements

All of these must be true:

- Every arm of section 2a has been evaluated on both test splits at seed 0 and its `results/` files are committed:
  **met** (the last was E4, 2026-12-18).
- The `outcomes_test.npz` and `outcomes_test_unfiltered.npz` files of all those runs are kept as
  private datasets with a manifest (section 2a says which); E10's needs the re-pack of session
  cell X1b. They hold per-probe answers, never images, but stay out of the repository. **Met**
  since 2026-12-25 (section 2a).

Platform: a Kaggle **CPU** notebook (no GPU needed). No dataset access is needed: the step
reads only the outcome files and the committed results.

Runtime: the bootstrap took about 2 minutes on the agent's CPU for a synthetic stand-in
(750 test images, 15 findings, 42 arms, 10,000 resamples). This is an **estimate**: the real
number depends on the size of the test split, so allow up to 30 minutes on a slow CPU.

## 2a. The compared arms (2026-12-06)

`scripts/09_compare_arms.py` reads the seed-0 test outcomes, filtered
(`outcomes_test.npz`) and unfiltered (`outcomes_test_unfiltered.npz`), of every arm below, and
**stops before computing anything** (exit 5, "input check failed") if one is missing, naming
each missing arm and the dataset to attach. Until 2026-12-06 a missing arm was left out without
a note. There is no option to skip an arm: if one cannot be had, the research lead decides, and
the decision is recorded (decisions log) before the list changes. The list is the arms stage
09 already read, as registered: E2 and every E3-E8 variant and budget (section 11; E3
`awq_w4` by the amendment of 2026-11-20, addition C), A1 at B2 (the secondary comparison,
amendment of 2026-11-08), E10 (item 14.3) and E10Q (clarification of 2026-11-14); plus E0,
which the secondary rows read (added 2026-12-06, confirmed by the research lead on 2026-12-06). E1,
E9, E5R, E7U and A2-A6 are not compared by stage 09 and are not on it. It is kept in
`src/medcompress/comparison_arms.py`; `tests/test_compared_arms.py` checks this table, the
card's needs text and the registry against it. Each dataset is named as the run cards record
it; every one is found by its manifest, not by its name.

<!-- compared arms: kept equal to src/medcompress/comparison_arms.py by tests/test_compared_arms.py -->
| Arm | Dataset to attach |
|---|---|
| `E0` | `r1-e0-test-outcomes` (RC-R1, `E0_test_outcomes`) |
| `E2` | `r1-e1-e2-test-outcomes` (RC-R1, `E2_test_outcomes`); seeds 1 and 2 (amendment of 2026-12-13): `e2-seed1-adapter`, `e2-seed2-adapter` (`E2_seed<k>_outcomes`) |
| `E3:w8` | `e3-seed0-handoff` (account 3, `E3_seed0_outcomes`) |
| `E3:w4` | `e3-seed0-handoff` (account 3, `E3_seed0_outcomes`) |
| `E3:w8a8` | `e3-seed0-handoff` (account 3, `E3_seed0_outcomes`) |
| `E3:awq_w4` | `e3-seed0-awq` (`E3_seed0_awq_w4_outcomes`) |
| `E4` | `e4-seed0-outcomes` (`E4_seed0_outcomes`) |
| `E5:magnitude@B1` | `e5-mag-b1-seed0` (`E5_seed0_magnitude_B1_outcomes`) |
| `E5:magnitude@B2` | the RC-E5 B2 test session's `E5_seed0_outcomes` (Soheil: magnitude and activation); seeds 1 and 2 (amendment of 2026-12-13): `e5-mag-b2-seed1`, `e5-mag-b2-seed2` (`E5_seed<k>_magnitude_B2_outcomes`) |
| `E5:magnitude@B3` | `e5-mag-b3-seed0` (`E5_seed0_magnitude_B3_outcomes`) |
| `E5:activation@B1` | `e5-act-b1-seed0` (`E5_seed0_activation_B1_outcomes`) |
| `E5:activation@B2` | the RC-E5 B2 test session's `E5_seed0_outcomes` (Soheil: magnitude and activation) |
| `E5:activation@B3` | `e5-act-b3-seed0` (`E5_seed0_activation_B3_outcomes`) |
| `E5:taylor@B1` | `e5-tay-b1-seed0` (`E5_seed0_taylor_B1_outcomes`) |
| `E5:taylor@B2` | the RC-E5 B2 test session's `E5_seed0_outcomes` (account 3: Taylor) |
| `E5:taylor@B3` | `e5-tay-b3-seed0` (`E5_seed0_taylor_B3_outcomes`) |
| `E6@B1` | `e6-b1-seed0` (`E6_seed0_B1_outcomes`) |
| `E6@B2` | the RC-E6 B2 test session's `E6_seed0_outcomes` (account 3) |
| `E6@B3` | `e6-b3-seed0` (`E6_seed0_B3_outcomes`) |
| `E7@B1` | `e7-b1-seed0` (`E7_seed0_B1_outcomes`) |
| `E7@B2` | RC-E7's seed-0 B2 test outcomes (Amir); seeds 1 and 2 (amendment of 2026-12-13): `e7-b2-seed1`, `e7-b2-seed2` (`E7_seed<k>_outcomes`) |
| `E7@B3` | `e7-b3-seed0` (`E7_seed0_B3_outcomes`) |
| `E8@B1` | `stamir/e8-b1-seed0` (`E8_seed0_B1_outcomes`) |
| `E8@B2` | `stamir/e8-b2-seed0` (`E8_seed0_B2_outcomes`) |
| `E8@B3` | `stamir/e8-b3-seed0` (`E8_seed0_B3_outcomes`) |
| `A1@B2` | `a1-b2-seed0` (`A1_seed0_outcomes`) |
| `E10` | `e10-seed0-outcomes` (X1's files re-packed, `E10_seed0_outcomes`) |
| `E10Q` | `e10q-seed0` (Z1, `E10Q_seed0_outcomes`) |
<!-- end of compared arms -->

**Nothing is missing (2026-12-25).** The step reads each run's per-probe outcomes files, which are never in git, and
stops if any of the 28 arms lacks its seed-0 test outcomes. The last four arms' were recovered with cell X3d (completion
page), every compared row equal to the committed one:

| Arm (seed 0) | Dataset |
|---|---|
| `E5:magnitude@B2`, `E5:activation@B2` | `soheiljafarifard/e5-mag-act-b2-test-outcomes` |
| `E5:taylor@B2` | `alexbd79/e5-tay-b2-test-outcomes` |
| `E6@B2` | `alexbd79/e6-b2-test-outcomes` |

E7 at B2 is `stamir/e7-b2-test-outcomes` and E4 `alexbd79/e4-seed0-outcomes`.
Whether Soheil's account can read the datasets of the other two accounts is not confirmed for all of them. The sharing
check, the datasets to attach and the cell are in `SESSIONS_2026-12-25_analyses.md`; it also says which of the open
recoveries this step does not read (E5R, E7U, E9, E4's decoded answers).

Main-tier seeds: the stop covers seed 0. Seeds 1 and 2 of the main tier did not run (the
futility rule, RC-E7 section 1); such an arm is read at seed 0 and listed under `incomplete`
in `choices.json`, as before.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** Soheil (CPU).
- **Kaggle settings:** no GPU (CPU); Internet off is fine.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; the seed-0 test outcomes, filtered and unfiltered, of all 28 compared arms: E0, E2, E3:w8, E3:w4, E3:w8a8, E3:awq_w4, E4, E5:magnitude@B1, E5:magnitude@B2, E5:magnitude@B3, E5:activation@B1, E5:activation@B2, E5:activation@B3, E5:taylor@B1, E5:taylor@B2, E5:taylor@B3, E6@B1, E6@B2, E6@B3, E7@B1, E7@B2, E7@B3, E8@B1, E8@B2, E8@B3, A1@B2, E10, E10Q (section 2a: the dataset of each).
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-C1"` and `SEED = None` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-C1`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - comparisons
  - comparisons, unfiltered test
  - tables and figures
- **Hand-offs it writes:** none (its results reach the others through git).
- **Results to commit:** the copies under `/kaggle/working/results_to_commit/` (`docs/team_setup.md`).
- **Session limits:** a T4 x2 session counts **once** against the weekly quota (measured 2026-10-19: a 17-minute T4 x2 session used 16 minutes). The session time limit is unknown here (TODO: the team checks on Kaggle). A training run saves its state every 50 updates and continues from it in a new session (`docs/team_setup.md`, "If a session stops").

## 3. Commands

**Use the notebook of `SESSIONS_2026-12-25_analyses.md`, section 3** (with RC-FU1 and RC-EX1): it gives this step only
the hand-offs it reads, and asks for the seed runs. The cell below attaches every hand-off it finds, so it stops if two
hand-offs of one run are attached (a recovered dataset beside the original).

One cell (Kaggle settings and inputs of section 2b; **Save Version -> Save & Run All**). It finds the shared data and the attached hand-offs by their manifests (`scripts/find_inputs.py`), stops with a clear message if the shared data are missing, and runs the steps of section 2b with `scripts/run_card.py`, which also checks that every hand-off the card reads is there. Then it links every attached outcomes hand-off into the outputs folder, and writes the files to commit under `/kaggle/working/results_to_commit/`.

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
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/run_card.py --card RC-C1 2>&1 | tee /kaggle/working/run_card_RC-C1.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
find -L /kaggle/working/outputs -name outcomes_test.npz | wc -l              # write this in section 6
find -L /kaggle/working/outputs -name outcomes_test_unfiltered.npz | wc -l   # the same number
```

`09_compare_arms.py` stops with "configuration incomplete" if the pre-registration is not
frozen or a setting is open; tell the agent through the inbox instead of filling it in. Seeds
follow the seed plan (pre-registration section 11 item 12, 2026-11-08): the main tier (E2, E7
and the comparator at B2) is compared on its 3 seeds (confirmatory, H1-H3); every other arm is
read at seed 0 and written as `<arm>_vs_E2_seed0` (exploratory); H4 is exploratory; an arm
with **2 seeds stops the step** (`SeedPlanError`). A main-tier arm with a missing seed is read
at seed 0 and listed under `incomplete` in `results/comparisons/choices.json` (with every arm's
tier and seeds under `tiers`); check that list before committing.

## 4. What to commit back

- `results/comparisons/` (every `comparison.csv` and `choices.json`), and the same for the
  unfiltered test, `results/comparisons_unfiltered/`. Since 2026-12-18 each `comparison.csv` has a
  `comparison_intervals.json` beside it: for every row with an interval, its bootstrap draws, the
  count of undefined draws and "reported" or "not estimable: <reason>" (pre-registration section
  10, amendment of 2026-12-18). A not-estimable interval is empty in its row; the point stays.
  Since 2026-12-19 (readings confirmed by the research lead) the same file holds the `p:` and
  `p_holm:` rows' counts (`p_value`: "reported" or "not estimable: ..."; a not-estimable p-value
  has no row), and the intervals built on a macro headline carry `reduced_draws` per finding.
- `results/summary/`, `paper/tables/`, `paper/figures/` and `docs/results/VERDICTS.md`
- This card with section 6 filled.

Check before committing: `git status` shows no `.npz` files.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Every arm compared | `incomplete` in `choices.json` | empty (otherwise rerun the missing seeds first) |
| Comparator chosen by the rule | `h3.comparator` in `choices.json` | the arm with the highest mean validation small-finding recall at B2 among E5 and E6 |
| Primary endpoints present | `results/comparisons/E7_vs_best/B2/comparison.csv` | `diff:` and `p_holm:` rows for both endpoints |
| Verdicts written | `docs/results/VERDICTS.md` | no hypothesis left `pending` |

**After the futility stop (note of 2026-12-25, before the run; accepted by the research lead the same day).** It changes no
analysis, threshold or verdict rule, only what "complete" means here. Two of these lines were written for three seeds of
every main-tier arm and cannot be met as worded. A complete run now gives: `incomplete` names exactly
three arms read at seed 0 only (`E3:w8`, `E5:activation@B3`, `A1@B2`) and none of E2, E7 at B2 or E5 magnitude at B2; the
primary endpoints are in `E7_vs_best_seed0/B2/comparison.csv`, with the three-seed rows in `E7_vs_best_3seed`. The
verdicts on PolypGen need RC-X2S's comparison step as well. Seen in a run on made-up outcomes, by names only.

## 6. Run report (filled by the person who ran it)

- Run by / date: Soheil, 2026-12-27 (`soheiljafarifard/notebook-a1-final-comparison`, CPU, 45 datasets, with RC-FU1)
- Commit actually used: `c19a212981a8c4330b28d498c68a9da601fb1729` (from its run report)
- Runs found: 34 of 34 (28 arms at seed 0, six runs of seeds 1 and 2), filtered and unfiltered test each
- Wall time of step 09: 1.0 min, unfiltered test 1.1 min, tables and figures 0.2 min
- Anything unusual: nothing reported. Summary lines: `comparisons: 34 of 34 runs found`, `comparisons: exit 0`, `Outcome:
  all steps ok`

**Committed unchanged** (`b27fe63`; the figures in `3cfa86e`), each file equal to the zip's byte for byte. The zip's SHA-256 is
`ae858605efe040c4e2c08ae838aa3f6223e01847c3ebbb97c0d33159c7005ca4`.

| Files | Number | CSV rows | SHA-256 |
|---|---|---|---|
| `results/comparisons/` | 119: 59 `comparison.csv`, 59 `comparison_intervals.json`, `choices.json` | 837 | `choices.json` `50828b49c8544934390067251d303ceeb5b38a40f36cf32ba5cb1e929c96c228` |
| `results/comparisons_unfiltered/` | 119, the same names | 837 | `choices.json` `11ab91ea0cb16ce4085779c81cee355af265005585c169fdac007af117a0986c` |
| `docs/runs/reports/run_report_RC-C1.md` | 1 | | `d2c080bff94ce30ac78426b27f8d8e2471ba88b0dae2f21a3db8d399bc1ed1f5` |
| `paper/figures/` | 8 PDFs | | in the commit |

**The summaries were rebuilt** from the repository (`06d2d83`) and equal those of the session in content: `all_rows.csv`
(25,703 rows), `by_arm.csv` (22,651 rows), `numbers.tex`, the tables and `VERDICTS.md`.

**Pass criteria** (by names, statuses and counts; no value read):

| Check | Result |
|---|---|
| `incomplete` | **pass**: exactly `E3:w8`, `E5:activation@B3` and `A1@B2`, on both internal tests |
| Comparator | **pass**: E5 magnitude, as in `results/seed_plan/comparator_B2.json`; the validation values are the same |
| Primary endpoints | **pass**: `diff:` and `p_holm:` rows of both in `E7_vs_best_seed0/B2`; the three-seed rows in `E7_vs_best_3seed/B2` have no `p_holm:` row, as they enter no verdict |
| No verdict `pending` | **pass since `d8dc25f`**: H1 to H4 are `exploratory` on the internal test, on PolypGen and combined. As the session wrote it: fail, H1 was `pending` on all three |

- **Why H1 was `pending`.** `verdict_h1` read the rows `<arm>_vs_E2` only, and stage 09 writes those for 3-seed
  confirmatory arms. After the futility stop it writes `<arm>_vs_E2_seed0`, so H1 found no row. H2 and H3 have a branch for
  this case (they read the `_seed0` row and say `exploratory`); H1 had none. No input was missing: `diff:drop_gap` is there for
  E7 and E5 magnitude at B2, on both tests. Soheil and Amir approved the same
  branch for H1 (note of 2026-12-27, `dc1e65c`), and it lists those two rows; no number changed.
- **Not estimable:** one interval, `tau:small_finding_recall` of H4's `accuracy_vs_clinical`, on both internal tests (the
  measure is undefined in more than 1% of the draws). Its point stays, and H4 is exploratory in any case.
