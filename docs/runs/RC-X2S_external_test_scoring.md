# Run card RC-X2S: PolypGen part B, the frozen set and the scoring of the 28 saved models

## 1. What and why

- Stage: S11 (D02 amendment 7; RC-X2 part B; the amendment of 2026-12-13, item 3; design
  record `docs/decisions/polypgen_part_b_2026-12-13.md`).
- Experiments: none trained. Scores the **28 models of item 3** on PolypGen, one model per
  session, from their saved hand-offs only, then runs the comparisons on PolypGen (CPU):
  - the 21 saved seed-0 models: E0, E1, E2, E10, E3 `w4`, `w8`, `w8a8`, `awq_w4`, E9, E5
    magnitude / activation / Taylor at B2, E6 B2, E7 B2, E5R B2, E7U B2, E7 B1, E7 B3, E8 B2,
    E10Q, E4;
  - the 6 seed models: E2, E7 B2 and E5 magnitude B2, seeds 1 and 2;
  - E5 activation B3 seed 0, from its rerun (H2's arm).

  The list is `src/medcompress/external_models.py` (`EXTERNAL_MODELS`); the card refuses any
  other model. The 19 models whose weights were never saved are scored on the internal tests
  only (a deviation, listed in the paper).
- Purpose: the external co-primary test. Each model gives `metrics_external.csv` (committed)
  and `outcomes_external.npz` (a private hand-off). The comparisons go to
  `results/comparisons_external/` and, without centre C4, `results/comparisons_external_noC4/`
  (a sensitivity analysis; images of unknown centre are left out of it too, and every sequence
  folder is its own bootstrap cluster: amendment of 2026-12-18). Without a map that set may hold
  positive images only: the balanced accuracy and the rows built on it (`diff:drop_gap`, `tau:*`)
  are then "not estimable", named with their reason in its `choices.json` (`not_estimable`) and
  written as no row, never as a zero; the small-polyp recall is still compared (reading (b),
  confirmed by the research lead 2026-12-17). No paper table reads that folder yet, and no
  per-centre performance is computed (per centre: counts only). Since 2026-12-18 every rows file
  and every `comparison.csv` has a `*_intervals.json` beside it (`metrics_external_intervals.json`,
  `comparison_intervals.json`): each interval's draws and undefined draws, and whether it is
  reported or not estimable (amendment of 2026-12-18); commit them with the rows. `VERDICTS.md` then gives each hypothesis per test and the two
  combined (`verdicts.combine_tests`: supported only if supported on both).
- Status: `ready` (2026-12-23). Section 2 is met, and the packed release is restored by a tested command
  (`scripts/polypgen.py restore`). **Session S1 ran on 2026-12-23** (section 6) and its release digest is
  committed: the other nine sessions are ready. The sessions:
  `SESSIONS_2026-12-23_polypgen_scoring.md`. **Go, 2026-12-22:** "decided by Soheil and Amir from the freeze's counts (small positives
  1,435 overall, 798 without C4), before any model was scored". **PolypGen permission received (2026-12-20; RC-X2
  section 6):** the hold of 2026-12-18 is lifted; RC-X2's download, freeze and vision scan ran on
  2026-12-22. Every PolypGen session runs on Soheil's or Amir's account, never on account 3, and every
  dataset holding PolypGen data is shared with the other of the two only.

## 2. Requirements

Blocked until all of these are committed; the status is set to `ready` then. **State, 2026-12-23:** 1 to
4 are met, one by one in section 2 of the session page.

1. RC-X2 part A: the licence, the centres and the overlap (its card, sections 3 to 6).
2. **The frozen set** (part A's CPU notebook, after `overlap`):
   `python scripts/polypgen.py freeze --root $POLYPGEN --private-dir $PRIVATE`. It writes the
   set to `$PRIVATE/external_test.csv` (file names: a private dataset, never committed) and
   `results/data/polypgen_external.csv` (counts) and `results/data/polypgen_external.json` (the
   digest and size) to commit. Every scoring session checks the attached set against the
   digest and stops on any difference. The freeze also draws the **image-reliance subset**
   (amendment of 2026-12-14): at most 1,000 images, seed 0, stratified by centre and label in
   proportion, images of unknown centre a stratum of their own (amendment of 2026-12-18); its size and digest are in the same record and checked the same way. The probe
   pass scores every image; the image-reliance passes and the mask audit score the subset only,
   and their results are reported with its size (`reliance_subset_images`).
3. **The fp16 vision scan of the frozen set** (the second amendment of 2026-11-13), for the
   student and the teacher, then the list:
   `python scripts/scan_vision_finite.py --model student --external $PRIVATE --external-images $POLYPGEN`
   (and `--model teacher`), then
   `python scripts/make_drop_list.py vision_scan_student.csv vision_scan_teacher.csv --external`.
   It writes `results/data/nonfinite_drop_external.csv` (hashed ids only). Scoring stops
   without it; an empty list means scanned, nothing dropped. The research lead said yes
   (2026-12-14) to committing it with hashed ids, as the internal list.
4. For H2's arm only: its rerun's `results/exploratory/rerun/E5_activation_B3_seed0/check.json`
   (round 1). If its validation rows differ from the committed ones, the card reads that
   rerun's thresholds; if its `removal.json` differs, that file too. The committed check
   decides; there is no flag. The model scored is always the rerun's (the only saved one): its
   `metrics_external.csv` sits in `results/E5/activation/B3/seed0/` beside the original
   model's internal rows, and the paper says so. **Met (2026-12-15):** the committed
   `check.json` says IDENTICAL and `removal.json` identical, so the committed thresholds and
   removal set are used (no override).

Platform: Kaggle, 1 T4 for the students, both T4s for E0 and E9 (the 7B teacher), as on the
internal tests. Inputs per session: the shared data, the PolypGen dataset, the frozen-set
dataset and the model's hand-offs (the card names them and stops if one is missing).

Runtime (the cap of the amendment of 2026-12-14): with N images in the frozen set, S in its
image-reliance subset (at most 1,000) and P_S mask-annotated positives in the subset, one model
does at most N + 3S + 3P_S forward passes (the probe on every image; the image-reliance base,
blank and other-image passes on the subset, the last only for a paired image; the audit's
original, lesion-masked and random-masked passes on the subset's masked positives):

    T = t x (N + 3 S + 3 P_S) + load time

t is the time of one yes/no probe at side 672 on a T4, measured in RC-S0b run 2 (synthetic
probes; D05): 0.414 s for the 3B student, 0.584 s for the base teacher (E0 adds its adapter
and runs on both T4s, so its t may differ). Not measured for the 2B (E10, E10Q) or the
quantized models. The count N + 3S + 3P_S is checked in the tests by counting the images a
model is asked to score. N, S and P_S come from the freeze's committed counts
(`polypgen_external:images`, `:reliance_subset_images`, `:reliance_subset_positives`). The
comparison session is CPU only (minutes to tens of minutes, as RC-C1).

## 2a. The scoring plan so far (2026-12-20; the session page with real times follows the freeze)

**Since 2026-12-23 the session page `SESSIONS_2026-12-23_polypgen_scoring.md` holds the plan**: the ten
sessions, their times with the frozen counts, the cell and the sharing check. What it changes here: the
release is attached packed (`stamir/polypgen-raw-packed`; `polypgen-raw` was never saved), and two of the 18
sharing gaps below are closed, `e7-b1-seed0` and `e7-b3-seed0` (Amir's RC-E8 runs of 2026-12-08 read
both).

The times need the frozen set's counts (N, S, P_S), so the session page is written after the
freeze. Prepared now: who runs each model, what it attaches, its GPUs, and how runs share a
notebook.

**Every session** runs on **Soheil's or Amir's account, never account 3**, in a **private**
notebook, and attaches `medcompress-data`, `polypgen-raw` and `polypgen-external-set` (Amir's,
shared with Soheil only) plus the model's own inputs below. Each model's outcomes are saved as a
dataset shared with the **other author's account only**: `MEDCOMPRESS_SHARE_WITH=stamir` on
Soheil's, `MEDCOMPRESS_SHARE_WITH=soheiljafarifard` on Amir's, set on its own line;
`save_dataset.py` refuses account 3 or anyone else for a `*_external_outcomes` hand-off. The
accounts below follow the owners of the inputs (fewest datasets to share), 14 models each.

| Model (`--only`) | Account | Its own inputs (by dataset name) | GPUs |
|---|---|---|---|
| `E0-s0` | Amir | `e0-teacher-adapter` | 2 (T4 x2) |
| `E9-s0` | Amir | `e0-teacher-adapter`, `e9-seed0-quantized` | 2 (T4 x2) |
| `E8-B2-s0` | Amir | `e2-seed0-adapter`, `g2-b2-seed0-pruned-s4` (E7 B2), `stamir/e8-b2-seed0` | 1 |
| `E10Q-s0` | Amir | `e10-seed0-adapter`, `stamir/e10q-seed0` | 1 |
| `E3-w4-s0`, `E3-w8-s0`, `E3-w8a8-s0` | Amir | `e2-seed0-adapter`, `alexbd79/e3-seed0-handoff` | 1 |
| `E3-awq_w4-s0` | Amir | `e2-seed0-adapter`, `alexbd79/e3-seed0-awq` | 1 |
| `E5-taylor-B2-s0`, `E6-B2-s0` | Amir | `e2-seed0-adapter`, `alexbd79/g2-b2-seed0-pruned-s2` | 1 |
| `E5R-B2-s0` | Amir | `e2-seed0-adapter`, `alexbd79/g2-b2-seed0-pruned-s5` | 1 |
| `E2-s2` | Amir | `alexbd79/e2-seed2-adapter` | 1 |
| `E7-B2-s2` | Amir | `alexbd79/e2-seed2-adapter`, `alexbd79/e7-b2-seed2` | 1 |
| `E5-magnitude-B2-s2` | Amir | `alexbd79/e2-seed2-adapter`, `alexbd79/e5-mag-b2-seed2` | 1 |
| `E1-s0` | Soheil | `e1-seed0-adapter` | 1 |
| `E2-s0` | Soheil | `e2-seed0-adapter` | 1 |
| `E10-s0` | Soheil | `e10-seed0-adapter` | 1 |
| `E4-s0` | Soheil | `soheiljafarifard/e4-seed0-quantized` | 1 |
| `E5-magnitude-B2-s0` | Soheil | `e2-seed0-adapter`, `g2-b2-seed0-pruned-s1a` | 1 |
| `E5-activation-B2-s0` | Soheil | `e2-seed0-adapter`, `g2-b2-seed0-pruned-s1b` | 1 |
| `E7-B2-s0` | Soheil | `e2-seed0-adapter`, `g2-b2-seed0-pruned-s4` | 1 |
| `E7U-B2-s0` | Soheil | `e2-seed0-adapter`, `g2-b2-seed0-pruned-s5b` | 1 |
| `E7-B1-s0` | Soheil | `e2-seed0-adapter`, `e7-b1-seed0` | 1 |
| `E7-B3-s0` | Soheil | `e2-seed0-adapter`, `e7-b3-seed0` | 1 |
| `E5-activation-B3-s0` (H2's arm, the rerun) | Soheil | `e2-seed0-adapter`, `e5-act-b3-seed0-pruned` | 1 |
| `E2-s1` | Soheil | `e2-seed1-adapter` | 1 |
| `E7-B2-s1` | Soheil | `e2-seed1-adapter`, `e7-b2-seed1` | 1 |
| `E5-magnitude-B2-s1` | Soheil | `e2-seed1-adapter`, `e5-mag-b2-seed1` | 1 |

The inputs are the hand-offs `external_models.py` names for each model (what
`runner.load_run_model` reads), mapped to the datasets the session pages record; the runner finds
each bundle by its manifest. The B2 seed-0 pruned models are RC-G2's (`-s1a` E5 magnitude, `-s1b`
E5 activation, `-s2` E5 Taylor and E6, `-s4` E7, `-s5` E5R, `-s5b` E7U; owners as corrected
2026-12-08). The comparison session (`--only compare`, CPU) attaches the 28
`*_external_outcomes` datasets and runs on either author's account.

**Two or more runs in one 12-hour notebook: yes,** by the chained pattern of 2026-12-08 (each run
its own folders, path roots, inputs list, dataset and time check; a hard stop 10 minutes before the
12 h; a failed run does not stop the next). Natural groups share inputs: E3's four; E5 Taylor and
E6; each seed's three models; E7 B1, B2, B3 and E8 B2. How many fit is set with the real times
after the freeze. A bound only: N is at most 8,037 (the paper's count of the release, not yet the
archive's) and S and P_S at most 1,000 each, so a 3B
student does at most 14,037 passes, 0.414 s x 14,037 = 1.6 h plus its load time, and the teacher
0.584 s x 14,037 = 2.3 h (E0 and E9 on both T4s; their t on two T4s and E0's adapter not
measured). t is not measured for the 2B (E10, E10Q) or the quantized models (E3, E4, E8, E9,
E10Q); `awq_w4` decoded about three times slower than the others on the internal tests (PC3).
Never two runs at once on the two T4s: not tested.

**Model datasets not recorded as shared with both `soheiljafarifard` and `stamir`** (from the
committed records: `SHARE OK` lines and the session pages; Kaggle's Sharing tab of each dataset is
what counts, so the owner checks it):

- `e1-seed0-adapter`
- `e2-seed1-adapter`
- `e2-seed2-adapter`
- `e3-seed0-handoff`
- `e3-seed0-awq`
- `g2-b2-seed0-pruned-s1a`
- `g2-b2-seed0-pruned-s1b`
- `g2-b2-seed0-pruned-s2`
- `g2-b2-seed0-pruned-s5`
- `g2-b2-seed0-pruned-s5b`
- `e7-b1-seed0`
- `e7-b3-seed0`
- `e4-seed0-quantized`
- `e7-b2-seed1`
- `e5-mag-b2-seed1`
- `e7-b2-seed2`
- `e5-mag-b2-seed2`
- `e5-act-b3-seed0-pruned`

(`e7-b2-seed2` and `e5-mag-b2-seed2`: Soheil's access is recorded, `stamir`'s only as asked.)
Recorded as read or shared by both: `medcompress-data`, `e0-teacher-adapter`, `e2-seed0-adapter`,
`e10-seed0-adapter`, `e9-seed0-quantized`, `g2-b2-seed0-pruned-s4`, `stamir/e8-b2-seed0`,
`stamir/e10q-seed0`.

## 2b. Shared data, hand-offs and the unattended run (2026-12-13)

- **Who:** Soheil and Amir, as section 2a assigns (2026-12-20); never account 3.
- **Kaggle settings:** GPU T4 x2 (one T4 is used for a student; both for E0 and E9);
  Internet on (the base models). The comparison session: no GPU.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; the PolypGen dataset
  (part A); the frozen-set dataset (part A's private folder, holding `external_test.csv`); the
  model's hand-offs, as the card names them (`python scripts/run_card.py --card RC-X2S --only
  <model> --dry-run` lists them: for example E2's adapter of the seed and the pruned model for
  a pruning arm; E2's adapter, E7's pruned model and the codes for E8). The comparison session
  attaches the 28 `<model>_external_outcomes` hand-offs.
- **Checks before anything runs:** the runner checks every hand-off the plan reads, the frozen
  set against its committed digest, and the committed non-finite list of PolypGen; a missing
  piece stops the run before a model is loaded.
- **Unattended:** `python scripts/run_card.py --card RC-X2S --only <model> --external-images
  $POLYPGEN --external-set $FROZEN`, one model per session.
- **Hand-offs it writes:** `<model>_external_outcomes` (per-probe answers, hashed ids; never
  images or file names).
- **Results to commit:** `metrics_external.csv` of the model; after the comparison session, the
  two comparison folders, the summaries and `VERDICTS.md`. The printed summary of a session
  shows no external-test number (the external rows are test rows: the cell's filter cuts
  `external_test` lines as it cuts `test` lines).

## 3. Steps

One session per model (its key: `E2-s0`, `E7-B2-s1`, `E5-magnitude-B2-s2`,
`E5-activation-B3-s0`, `E3-w8-s0`, ...; `python scripts/run_card.py --card RC-X2S --only x`
lists them):

```bash
python scripts/run_card.py --card RC-X2S --only E7-B2-s0 \
    --external-images $POLYPGEN --external-set $FROZEN --save-dataset <user>/<slug>
```

Each writes the hand-off `<model>_external_outcomes` (for example
`E7_seed0_B2_external_outcomes`). After all 28, one CPU session with every external hand-off
attached:

```bash
python scripts/run_card.py --card RC-X2S --only compare
```

The notebook cells, with the dataset names and the restore of the packed release, are in
`SESSIONS_2026-12-23_polypgen_scoring.md`.

## 4. What to paste back and commit

- Per model: `results/<run>/metrics_external.csv`. Never commit the outcomes, the images, the
  frozen set or file names.
- After the comparisons: `results/comparisons_external/`, `results/comparisons_external_noC4/`,
  the regenerated summaries and `docs/results/VERDICTS.md`.
- Blinding: the external rows are test rows. Report SHA-256 checks, file lists and row counts
  only.

## 5. Pass criteria

| Check | Pass if |
|---|---|
| Release | restored from the pack; previews and total size as in `results/data/polypgen_release.json`; from the second session on, the digest over all 26,920 files as committed |
| Frozen set | the attached set matches the committed digest and size |
| Non-finite list | `results/data/nonfinite_drop_external.csv` is committed before any scoring |
| Each model | its `metrics_external.csv` and its hand-off are written; the session ends `ok` |
| H2's arm | scored with the thresholds and removal set the committed `check.json` selects |
| Comparisons | both folders written; every one of the 28 models present or named as missing |

## 6. Run report (filled by the person who ran it)

- **The release digest** (from S1, 2026-12-23; `results/data/polypgen_release_tree.json`, committed unchanged,
  SHA-256 of the file `7783c7303f4b03d1d305ca9e08cc625b5c46099f309bec89f96d0ae054054b9b`): files 26920, bytes
  3874764911, sha256 `242bf0e5bf98e43bee8ceff8996641811c92c9cb0d3cdd8ff5bb9ee0e064e604`. Every later session must
  print it with `(as committed)`.
- **S1's counts, as printed** (the paper's denominators; in brackets the size before the drop):

```text
frozen set: 6323 images, digests as committed; 19 on the non-finite list, all in the set; 6304 are scored
after the drop (before it):
  images: 6304 (6323)
  positives: 2769 (2786)
  negatives: 3535 (3537)
  small_positives: 1424 (1435)
  clusters: 1324 (1334)
  reliance_subset_images: 996 (1000)
  reliance_subset_positives: 437 (441)
  images:without_C4: 2383 (2393)
  positives:without_C4: 1656 (1666)
  negatives:without_C4: 727 (727)
  small_positives:without_C4: 789 (798)
  clusters:without_C4: 1087 (1097)
  reliance_subset_images:without_C4: 375 (379)
  reliance_subset_positives:without_C4: 260 (264)
  images:C4: 207 (207)
  positives:C4: 138 (138)
  negatives:C4: 69 (69)
  small_positives:C4: 82 (82)
  clusters:C4: 207 (207)
  reliance_subset_images:C4: 33 (33)
  reliance_subset_positives:C4: 22 (22)
  images:unknown: 3714 (3723)
  positives:unknown: 975 (982)
  negatives:unknown: 2739 (2741)
  small_positives:unknown: 553 (555)
  clusters:unknown: 30 (30)
  reliance_subset_images:unknown: 588 (588)
  reliance_subset_positives:unknown: 155 (155)
our images: train 4513, val 390, test 512
frozen images within 4 dHash bits of one of ours (of 6323):
  train: 153 (2.42 % of the frozen set)
  val: 48 (0.76 % of the frozen set)
  test: 22 (0.35 % of the frozen set)
  val or test: 64 (1.01 % of the frozen set)
SCORING CHECKS OK
```

  - The scored set: 6,304 = 2,769 positives + 3,535 negatives = 2,383 (without C4) + 207 (C4) + 3,714
    (unknown centre).
  - The 19 dropped images: 17 positives and 2 negatives, 11 of them small; 10 without C4, 0 in C4, 9 of
    unknown centre; 4 in the reliance subset.
  - C4's 207 images form 207 clusters (single frames only).
  - The images near ours are reported, not a stop and not a reason to remove any (reading of 2026-12-23).
- **Sessions run** (one report has one file name in every session, so each is committed with its model's name):

| Session | Model | Commit | Dataset | Committed, unchanged (SHA-256) |
|---|---|---|---|---|
| S1, 2026-12-23, Soheil | `E2-s0` | `27fe828` | `soheiljafarifard/x2s-e2-s0` (2 files; `SHARE OK`, `stamir`) | `results/E2/nobudget/seed0/metrics_external.csv` (91 rows, `ab6ae1746b5451ea93171b573f43187afdaa717a03eca28a6c5c7495e2cac2d3`); `metrics_external_intervals.json` (`f9c5a33e0a4708705388d67bcec6e6609379eae148995f8715358210a039d832`); `docs/runs/reports/run_report_RC-X2S_E2-s0.md` (`74908caf1b9b980e7e55e6e00aa22345085a108f9a2c890d96495045056aeaed`) |

- **S1's times:** restore 8.3 min (3.87 GB; 2,679.3 GB still free in `/kaggle/temp`); external test 73.8 min
  (132 min estimated).
- **Not committed:** S1's `environment.json`. The committed one of E2 seed 0 has the same three stages but other
  content (another SHA-256), and the session page does not list the file. Every session returns one; the research
  lead decides.
- Anything unusual: nothing reported.
