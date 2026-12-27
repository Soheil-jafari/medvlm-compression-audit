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
  confirmed by the research lead 2026-12-17). Since 2026-12-25 an appendix table reads that folder. The
  same session writes the four metrics per centre to `results/exploratory/polypgen_centres/`: exploratory, not
  pre-registered, descriptive only (pre-registration, section 10, note of 2026-12-25; `scripts/polypgen_centres.py`). Since 2026-12-18 every rows file
  and every `comparison.csv` has a `*_intervals.json` beside it (`metrics_external_intervals.json`,
  `comparison_intervals.json`): each interval's draws and undefined draws, and whether it is
  reported or not estimable (amendment of 2026-12-18); commit them with the rows. `VERDICTS.md` then gives each hypothesis per test and the two
  combined (`verdicts.combine_tests`: supported only if supported on both).
- Status: `ready`. **The scoring is done: 28 of 28 models** (2026-12-24; section 6). **What is left is the comparison
  step** (`--only compare`, CPU), so the card stays `ready`: its 28 inputs exist, and its cell is in
  `SESSIONS_2026-12-25_analyses.md`, section 4. The packed release is restored by a tested command
  (`scripts/polypgen.py restore`). The scoring sessions:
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
| `E1-s0` | Soheil | `1-seed0-adapter` (its title is `e1-seed0-adapter`) | 1 |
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

- `1-seed0-adapter` (title `e1-seed0-adapter`)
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
  `results/exploratory/polypgen_centres/` (`values.csv`, `groups.csv`), the rebuilt summaries and `docs/results/VERDICTS.md`.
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
| Metrics per centre (added 2026-12-25) | `values.csv` and `groups.csv` written; the log's "whole set: 112 values of 28 models" line has a largest difference of about 0 |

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
| S2, 2026-12-24, Soheil | `E5-magnitude-B2-s0` | `65c4480` | `soheiljafarifard/x2s-e5-magnitude-b2-s0` (2 files; `SHARE OK`, `stamir`) | `results/E5/magnitude/B2/seed0/metrics_external.csv` (88 rows, `5a5c24c3523e52efee701e743cfb13cef85afa8daad85205fae379d4b42f8924`); `metrics_external_intervals.json` (`b039ee0586244eb2d7db5f3b20c4dcb695223d22b2fe68c0b5d913ed28320fae`); `docs/runs/reports/run_report_RC-X2S_E5-magnitude-B2-s0.md` (`3dacc76db0d4923392157f2ac98541f36faa63e3c4713fdb018a3a8d3dcd8371`) |
| S2, 2026-12-24, Soheil | `E5-activation-B2-s0` | `65c4480` | `soheiljafarifard/x2s-e5-activation-b2-s0` (2 files; `SHARE OK`, `stamir`) | `results/E5/activation/B2/seed0/metrics_external.csv` (76 rows, `d8198d732130a03aff0e2c3fca57330b4f644c9aa564483d2bfaf0d85b8ae30c`); `metrics_external_intervals.json` (`452e06f7bafb28c142333ddc012637d1a873cb7d946263bb33b820fdd3365b1d`); `docs/runs/reports/run_report_RC-X2S_E5-activation-B2-s0.md` (`670e29a029e41b96ae0e47cf67aba7e7a9a91a9391ccc5f4a3ccd6fc355692d3`) |
| S2, 2026-12-24, Soheil | `E7-B2-s0` | `65c4480` | `soheiljafarifard/x2s-e7-b2-s0` (2 files; `SHARE OK`, `stamir`) | `results/E7/B2/seed0/metrics_external.csv` (91 rows, `f66711f5bbbcf2d25bc7703f7b821b1d35a0987bc5afa2f969a2759e4cc81cf6`); `metrics_external_intervals.json` (`6bc2e7484f98d2a68403551ea39a8a30d7c8d1e8ce2883102b82b1294ab0db9f`); `docs/runs/reports/run_report_RC-X2S_E7-B2-s0.md` (`8ec985d6b9c24329ff9cce7de4dbd3d77ec0b27e25cad56cc14ac7a5307a8e89`) |
| S2, 2026-12-24, Soheil | `E7U-B2-s0` | `65c4480` | `soheiljafarifard/x2s-e7u-b2-s0` (2 files; `SHARE OK`, `stamir`) | `results/E7U/B2/seed0/metrics_external.csv` (91 rows, `7345a2289970d552991c23d998c69c855ca79896a40bb2e61072c61f72e58428`); `metrics_external_intervals.json` (`17657d23b618136950064b8817e688672c6c3a8ad456198407eef45c738e431e`); `docs/runs/reports/run_report_RC-X2S_E7U-B2-s0.md` (`81f0015a247eb40c5640b4b5d1c706fd7c275528cc8df3ee0761e6da51ec8cb2`) |
| S3, 2026-12-24, Soheil | `E7-B1-s0` | `65c4480` | `soheiljafarifard/x2s-e7-b1-s0` (2 files; `SHARE OK`, `stamir`) | `results/E7/B1/seed0/metrics_external.csv` (91 rows, `a1b4a5e6d72869048faec86ff7041373fce4e9f0cc33698120a0096895e1c2df`); `metrics_external_intervals.json` (`e856e1a9c7c7ab51afaf6613b089f5d34faa1323d9f45b982e355adc5f288028`); `docs/runs/reports/run_report_RC-X2S_E7-B1-s0.md` (`26423595ccbdb85458e0f614e069277470a26a5c967f86a5e38814fc9c031cc6`) |
| S3, 2026-12-24, Soheil | `E7-B3-s0` | `65c4480` | `soheiljafarifard/x2s-e7-b3-s0` (2 files; `SHARE OK`, `stamir`) | `results/E7/B3/seed0/metrics_external.csv` (91 rows, `6ef061beefdf97d99760b29a02d22775610965999a998af9178ce5fe80163ec9`); `metrics_external_intervals.json` (`5f72f539e778dfeb9bfabd5225f559f7a3de84276c5fa375bdeafb3b500802d3`); `docs/runs/reports/run_report_RC-X2S_E7-B3-s0.md` (`31c637211bec169bc1ca13e36b0a0bdc35f15747be4b092abda8171d9178ee96`) |
| S3, 2026-12-24, Soheil | `E5-activation-B3-s0` | `65c4480` | `soheiljafarifard/x2s-e5-activation-b3-s0` (2 files; `SHARE OK`, `stamir`) | `results/E5/activation/B3/seed0/metrics_external.csv` (76 rows, `9e34264a61ddf1ff72e4466c1ada6151f60626ab0636f320183c2c378441a29d`); `metrics_external_intervals.json` (`fe7c2865451f435236d2224f09538af0d9ed764fe80de35fa3e96dc4bef682ea`); `docs/runs/reports/run_report_RC-X2S_E5-activation-B3-s0.md` (`1ed919d4a8a471f58c153eda8dac31f9eb8684273b451f9459d17ddf40789dbc`) |
| S4, 2026-12-24, Soheil | `E10-s0` | `65c4480` | `soheiljafarifard/x2s-e10-s0` (2 files; `SHARE OK`, `stamir`) | `results/E10/nobudget/seed0/metrics_external.csv` (92 rows, `314051c6399a027b4b0b0d60da67d52dd0a90fcf3edbc216d1dd80b8020e5e98`); `metrics_external_intervals.json` (`d6553fd40a09b8e7a4adb74cc2873797a31ce1de87113867d4597bed91acbc22`); `docs/runs/reports/run_report_RC-X2S_E10-s0.md` (`1816aad7ab161434ed4b954de06e5af1ab00b1f2412c834187434e36255c207b`) |
| S4, 2026-12-24, Soheil | `E4-s0` | `65c4480` | `soheiljafarifard/x2s-e4-s0` (2 files; `SHARE OK`, `stamir`) | `results/E4/nobudget/seed0/metrics_external.csv` (91 rows, `e8090de5f5e6ff1ecd7a739a0f9f3b5997b9979d53cb6a2a963417e9bd4135c3`); `metrics_external_intervals.json` (`a87b11075ea595656e0b6824aea9d8ece01a2dcd8832ff4577fcd9ed4e4256a1`); `docs/runs/reports/run_report_RC-X2S_E4-s0.md` (`b7c234343c77716cc9639a0c4bbc61752d7075b00c0e72b487adc25f395eb3dc`) |
| S5, 2026-12-24, Soheil | `E2-s1` | `65c4480` | `soheiljafarifard/x2s-e2-s1` (2 files; `SHARE OK`, `stamir`) | `results/E2/nobudget/seed1/metrics_external.csv` (91 rows, `a7cc1713b8f52b5f91b4479228363384c1c8a78857513219ecc5598e2f116ef3`); `metrics_external_intervals.json` (`b8dd3dbb59d3df3eef2e6f01c68ff4294f229bb3c19f3e7770a92e9661fa5dec`); `docs/runs/reports/run_report_RC-X2S_E2-s1.md` (`7ed98c9ac671c401287aa813ed566304025bc9b40afc124d49889ca203f0aa0e`) |
| S5, 2026-12-24, Soheil | `E7-B2-s1` | `65c4480` | `soheiljafarifard/x2s-e7-b2-s1` (2 files; `SHARE OK`, `stamir`) | `results/E7/B2/seed1/metrics_external.csv` (91 rows, `e1c38ae13a1f3786a2fcaf50bb3f08e98a210780f3d539195ed4b3ea3b75b4ab`); `metrics_external_intervals.json` (`24dbf7fc947885709e82cef5f9ead7538679c3ccebdedb8a8b6000f8194bd755`); `docs/runs/reports/run_report_RC-X2S_E7-B2-s1.md` (`3246ca4a0e4721f320ed55fa11a05e60473d1d759dd5ca4c364b9a36d2a4cee6`) |
| S5, 2026-12-24, Soheil | `E5-magnitude-B2-s1` | `65c4480` | `soheiljafarifard/x2s-e5-magnitude-b2-s1` (2 files; `SHARE OK`, `stamir`) | `results/E5/magnitude/B2/seed1/metrics_external.csv` (91 rows, `b6d1e27dab446b99101f6f9170edc85ab4174553a15214fdf5b196aa0b322d96`); `metrics_external_intervals.json` (`b939739517703e9f292768a308cb6c20852d41c34b5541e6fbf9348524535c90`); `docs/runs/reports/run_report_RC-X2S_E5-magnitude-B2-s1.md` (`5605378e8263c72a50d48f3150d0d282ab70a08802b7858ecc184259e16fcb9b`) |
| S4 top-up, 2026-12-24, Soheil | `E1-s0` | `65c4480` | `soheiljafarifard/x2s-e1-s0` (2 files; `SHARE OK`, `stamir`) | `results/E1/nobudget/seed0/metrics_external.csv` (91 rows, `4d8e03689cd2de09455959137dfc5418b47a683df3fb27379ed24982127bc6b4`); `metrics_external_intervals.json` (`327713fa1ea90c28359bda5ee6d47b8a7ef00bdaec61ab2f6aad3c95f854f674`); `docs/runs/reports/run_report_RC-X2S_E1-s0.md` (`b364855856ad261ba8fab2b4571ca4d8a201e08ffef33f569f1f200bb4db447e`) |
| A1, 2026-12-24, Amir | `E0-s0` | `65c4480` | `stamir/x2s-e0-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E0/nobudget/seed0/metrics_external.csv` (92 rows, `0503c4d9cfae2023152c95afab2ab1330fa0a4aaf5179c024ca06fa384ef2f94`); `metrics_external_intervals.json` (`de336f970d6c207202878838dcead37602f9ef4dd1d2f5d5cbfb819b86310e52`); `docs/runs/reports/run_report_RC-X2S_E0-s0.md` (`aab23d5b0a0ceb47e8dd1acdf903f3ef56c30047d326b7b85db7fc141c908bd2`) |
| A1, 2026-12-24, Amir | `E9-s0` | `65c4480` | `stamir/x2s-e9-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E9/nobudget/seed0/metrics_external.csv` (92 rows, `599c143a8bb12121288aa77a07ebd77c8a249ddb926953844c310c43e6e9ece4`); `metrics_external_intervals.json` (`7bf9165463a206fb93402741d4d039e7e5a578a223ad311288b40ecd1e67c212`); `docs/runs/reports/run_report_RC-X2S_E9-s0.md` (`62445ce1607b0099da42bf19fb5a6d99037a806c4abf00dca14332f93dd84224`) |
| A2, 2026-12-24, Amir | `E3-w4-s0` | `65c4480` | `stamir/x2s-e3-w4-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E3/w4/nobudget/seed0/metrics_external.csv` (91 rows, `1a8c93978d992a84d5d720eaed245cfa576616af61aa4bd6bbd12cddac5db023`); `metrics_external_intervals.json` (`459564fc04cb30318ae60f45533e8ebd4b7b1617c61abc8cbad5bba820303a11`); `docs/runs/reports/run_report_RC-X2S_E3-w4-s0.md` (`6d6cb2ec7cacc63e283e1f19f857b45e696f289a195137596a93f2b4c3602f8c`) |
| A2, 2026-12-24, Amir | `E3-w8-s0` | `65c4480` | `stamir/x2s-e3-w8-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E3/w8/nobudget/seed0/metrics_external.csv` (91 rows, `e24294682d8d7b07701d47ae305412de41d8cc47e94398179288e3724e6051e5`); `metrics_external_intervals.json` (`bbb1ff21854ca793d33b5f84c077c74d61435aaf6d5c6796bae735d852796a27`); `docs/runs/reports/run_report_RC-X2S_E3-w8-s0.md` (`112bef7cf32c0c792a46ffb35374a38c095ad2a22840a2106d1564bbd296116f`) |
| A2, 2026-12-24, Amir | `E3-w8a8-s0` | `65c4480` | `stamir/x2s-e3-w8a8-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E3/w8a8/nobudget/seed0/metrics_external.csv` (91 rows, `b9fae7182f2391a42f28c938c164f7f1ac1aafed29c52db456151f544889f6ba`); `metrics_external_intervals.json` (`e6b3e7900b206f5999bdfc989dc0358093701db3d813f9c3145b9f2747fbdec1`); `docs/runs/reports/run_report_RC-X2S_E3-w8a8-s0.md` (`243e8b8718cf268f603fada51a7eecd292231e02cc643b80c39c75a91e5ef6a8`) |
| A2, 2026-12-24, Amir | `E10Q-s0` | `65c4480` | `stamir/x2s-e10q-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E10Q/nobudget/seed0/metrics_external.csv` (92 rows, `9cf55a584c182c1e5b0ab16bbb958d6cfd67b6062952058848d74f6353982e9a`); `metrics_external_intervals.json` (`e8d4f9fbbb385c776dc63b41573ac7b208b5c35384d2290e833e35a0ce89fc10`); `docs/runs/reports/run_report_RC-X2S_E10Q-s0.md` (`09a6a7e9f262a207bece9b07fd69d38cda7b5d8d8c52335cf79be4432339fbf1`) |
| A3, 2026-12-24, Amir | `E3-awq_w4-s0` | `65c4480` | `stamir/x2s-e3-awq-w4-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E3/awq_w4/nobudget/seed0/metrics_external.csv` (91 rows, `649816c98ff1996ee1593e62c7f6000b1ae224578f3fb20038725ac0d43923c4`); `metrics_external_intervals.json` (`066befb1c0b9730604513fc4f25766fd74f656c3c0bf9eab8eb0d4dc19fec010`); `docs/runs/reports/run_report_RC-X2S_E3-awq_w4-s0.md` (`163fe9d0e453db2cef8dfa8e949fd520213e342c0623cb5401032ef17dc8bc2d`) |
| A3, 2026-12-24, Amir | `E8-B2-s0` | `65c4480` | `stamir/x2s-e8-b2-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E8/B2/seed0/metrics_external.csv` (91 rows, `3ba3d82e8b24ce39dff082140660d49720ed984f44a67e380d9c65b3d7787c4b`); `metrics_external_intervals.json` (`c589c6566dc0bb70375ca840f090974bafe735525581e997a7747be6bb3b2044`); `docs/runs/reports/run_report_RC-X2S_E8-B2-s0.md` (`de34a3b1795c186b3be741f45ef343803d312917646d5b828f861d73d03aba0a`) |
| A4, 2026-12-24, Amir | `E5-taylor-B2-s0` | `65c4480` | `stamir/x2s-e5-taylor-b2-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E5/taylor/B2/seed0/metrics_external.csv` (91 rows, `ef3edaf2b388f402619520b327c2fb037d57ca43a1fa5160463442eae6f095ad`); `metrics_external_intervals.json` (`1e29342f73d3e8b32d7b7de20fe90007b5b012e34f139a02cd21e2eaea072dd2`); `docs/runs/reports/run_report_RC-X2S_E5-taylor-B2-s0.md` (`ec6cf53a892d397c9eaff2457c115ec3d6c4f927f3e6f6eefd1f6ca63bc0a219`) |
| A4, 2026-12-24, Amir | `E6-B2-s0` | `65c4480` | `stamir/x2s-e6-b2-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E6/B2/seed0/metrics_external.csv` (82 rows, `c164fd299a834e6e51f6b5987f4dabbdf65a6a8c4ce3b1c167e3cbcac6ef78b4`); `metrics_external_intervals.json` (`9d96e1592e9b27e1fbbfc6dd6a0c26ead2c2f3aec6080bd6fe17ca3eb26983c5`); `docs/runs/reports/run_report_RC-X2S_E6-B2-s0.md` (`66d391cb1d7b8510bb5c1e8941d547df7a76864f69c88db8d9438c9d15449f59`) |
| A4, 2026-12-24, Amir | `E5R-B2-s0` | `65c4480` | `stamir/x2s-e5r-b2-s0` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E5R/B2/seed0/metrics_external.csv` (73 rows, `7ce9dd0d566c131be0fcf89ef1328b5d7b73e446bbad1fa6d30d1a8c5638afc6`); `metrics_external_intervals.json` (`8e4014fbfac4eb836cf687e3a1d61c555373a06704ffb917f7cb52a9f38a6e1d`); `docs/runs/reports/run_report_RC-X2S_E5R-B2-s0.md` (`0fd55fc607aecea51adf6d8f9f6ad00fa4f330492fb374210b2445cf6cefb02c`) |
| A5, 2026-12-24, Amir | `E2-s2` | `65c4480` | `stamir/x2s-e2-s2` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E2/nobudget/seed2/metrics_external.csv` (91 rows, `8426b1a229db644bf307938ec26c728718ac0821260a7a64719da3ab7a2c7de9`); `metrics_external_intervals.json` (`a6a328228a71fc201e84740a978a52687e9aa08584d6d74a1e1693a73e00486a`); `docs/runs/reports/run_report_RC-X2S_E2-s2.md` (`026dd74769a21ee4887a6722f5f9769e75b5d4cd7188ed1e26098cae4d8ba967`) |
| A5, 2026-12-24, Amir | `E7-B2-s2` | `65c4480` | `stamir/x2s-e7-b2-s2` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E7/B2/seed2/metrics_external.csv` (91 rows, `cc9cea12342e7c160c87e70b208e7c88807bcb1b18bcf39b4753ab4c611821e0`); `metrics_external_intervals.json` (`ab879e0ac2c633ab6cc5e6da1e7e592431320405127df6d29054f1774801aa80`); `docs/runs/reports/run_report_RC-X2S_E7-B2-s2.md` (`3fe0c0d7aadf2f61ebcba589b1a5c8a2738cd66625185a1328c2812e194b771d`) |
| A5, 2026-12-24, Amir | `E5-magnitude-B2-s2` | `65c4480` | `stamir/x2s-e5-magnitude-b2-s2` (2 files; `SHARE OK`, `soheiljafarifard`) | `results/E5/magnitude/B2/seed2/metrics_external.csv` (88 rows, `88faff4d2185642bff66718ba0762a81a367530b658cda26e60ad38bb45def37`); `metrics_external_intervals.json` (`c9de1ee1d8c719f3c48dbab3ed9ae92458afe129453d81e7eb3b1eb6975bd1f4`); `docs/runs/reports/run_report_RC-X2S_E5-magnitude-B2-s2.md` (`97354411f30a755c2114020340649bd239471981a6bf34c737715e504ae7cc91`) |

- **S1's times:** restore 8.3 min (3.87 GB; 2,679.3 GB still free in `/kaggle/temp`); external test 73.8 min
  (132 min estimated).
- **The runs of 2026-12-24** were two notebooks: S2 with S3 (seven models), S4 with S5 (five). Both restores printed
  S1's digest `(as committed)` and `RESTORE OK` (5.9 and 9.5 min), and every model dropped the 19 images (6,323 ->
  6,304). Minutes per model: `E5-magnitude-B2-s0` 68.5, `E5-activation-B2-s0` 67.2, `E7-B2-s0` 66.1, `E7U-B2-s0` 67.5, `E7-B1-s0` 70.8, `E7-B3-s0` 61.5, `E5-activation-B3-s0` 64.0, `E10-s0` 34.4, `E4-s0` 76.4, `E2-s1` 71.7, `E7-B2-s1` 65.1, `E5-magnitude-B2-s1` 65.9.
- **`E1-s0` ran in a top-up** (79.4 min; restore 9.2 min, digest `(as committed)`). S4's cell had printed
  `not run (one of: e1-seed0-adapter is not attached)`. The dataset was attached: `e1-seed0-adapter` is its title, its
  address is `1-seed0-adapter`, and the cell searches the mounted paths, which hold the address. The top-up ran with
  the address in the row and no other change to the cell.
- **Why the row counts differ:** the reliability rows are written for non-empty confidence bins only, and undefined
  values are left out. So `lesion_mask_margin_effect` is in E10's file and in no 3B student's, as on the internal
  tests (`docs/decisions/audit_nonfinite_2026-11-25.md`).
- **Every primary row is there** (checked by name and presence, no value read): all 14 files hold
  `op_small_finding_recall`, `small_finding_recall`, `lesion_mask_effect`, `op_macro_balanced_accuracy`,
  `macro_balanced_accuracy` and `auroc:polyp`, each with both interval bounds, and each is `reported` in the intervals
  file. The names missing against a 91-row file: `reliability_share`, `_accuracy` and `_confidence` for bins 7 to 11
  (E5 activation at B2 and B3, 76 rows) and for bin 7 (E5 magnitude at B2, seed 0, 88 rows).
- **Amir's 14 models** ran on 2026-12-24 as three notebooks: A1 with A2, A3 with A4, and A5. Each restore printed S1's
  digest `(as committed)` and `RESTORE OK` (6.9, 7.5 and 17.8 min), and every model dropped the 19 images. Minutes per
  model: `E0-s0` 113.3, `E9-s0` 126.9, `E3-w4-s0` 83.9, `E3-w8-s0` 78.1, `E3-w8a8-s0` 76.8, `E10Q-s0` 37.1, `E3-awq_w4-s0` 92.5, `E8-B2-s0` 68.0, `E5-taylor-B2-s0` 66.6, `E6-B2-s0` 64.1, `E5R-B2-s0` 66.0, `E2-s2` 73.5, `E7-B2-s2` 65.8, `E5-magnitude-B2-s2` 66.4;
  18.0 h in all.
- **All 28, checked on the committed files** (by name and presence, no value read): 28 models, each with its rows, its
  intervals, its run report and its environment file; no primary row is missing, overall accuracy included, and every
  one of them has an interval that is `reported`. Against the 91-row file only `reliability_*` rows of empty bins are
  missing: bin 7 for E5 magnitude at B2, seeds 0 and 2 (88 rows); bins 7 to 9 for E6 (82); bins 7 to 11 for E5
  activation at B2 and B3 (76); bins 7 to 12 for E5R (73). E0, E9, E10 and E10Q have `lesion_mask_margin_effect` too (92).
- **The three addresses in question are confirmed** by the input paths in Amir's run reports:
  `alexbd79/e3-seed0-handoff`, `alexbd79/e3-seed0-awq` and `alexbd79/g2-b2-seed0-pruned-s5`.
- **Environment files** (research lead, 2026-12-24): each session's `environment.json`, unchanged, as
  `environment_external_<model>.json` beside the model's external files. Its stage `06_evaluate` is the external
  session's (the same versions as in the run report); its other stages are copies of the internal file, which stays as
  it was. SHA-256: `E2-s0` `50b0c8bd2189b8731d9f20d75715fec2c8ee18d0878042b45d54a68c9b60383c`; `E1-s0` `a69b11992802cddb16257ffe3014897435149652a7eaa481f8cb6972dc7e71dc`; `E10-s0` `50b0c8bd2189b8731d9f20d75715fec2c8ee18d0878042b45d54a68c9b60383c`; `E2-s1` `680007f91f26cd31bf34307acb6df11ecc563f9f6c8d651d637021f66b4c9e8d`; `E4-s0` `a726529de3a78d77a92be086a76f7082ffc6f9b214066b932497cd9a7b7a47c4`; `E5-activation-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E5-activation-B3-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E5-magnitude-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E5-magnitude-B2-s1` `fa862e8187b41d5b4e596d4999515b0db8e1196d5eca5a06973e1482cbd89e0a`; `E7-B1-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E7-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E7-B2-s1` `fa862e8187b41d5b4e596d4999515b0db8e1196d5eca5a06973e1482cbd89e0a`; `E7-B3-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E7U-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E0-s0` `b633ae48b4ba3cb0eb75a26c19aac566891e293be173a78d977b72a457b0d8b1`; `E9-s0` `d28dff2e32f601d7cd011d29dbb201811d9ec2d2da563bd67922751dfde1fab3`; `E3-w4-s0` `d906e468a7c9d037b4baefb4794dc909774323786b19fca6a0273e4aaec4f6f8`; `E3-w8-s0` `d906e468a7c9d037b4baefb4794dc909774323786b19fca6a0273e4aaec4f6f8`; `E3-w8a8-s0` `d906e468a7c9d037b4baefb4794dc909774323786b19fca6a0273e4aaec4f6f8`; `E10Q-s0` `328fed0ed6682b01782d966a789823e87e29343c0ca87f4591de4ac2372efcae`; `E3-awq_w4-s0` `d906e468a7c9d037b4baefb4794dc909774323786b19fca6a0273e4aaec4f6f8`; `E8-B2-s0` `d906e468a7c9d037b4baefb4794dc909774323786b19fca6a0273e4aaec4f6f8`; `E5-taylor-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E6-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E5R-B2-s0` `c4d3a25437d66b34474c38fed4946a4a17f4b63d90ed072f7bc1db699c8ab8e4`; `E2-s2` `680007f91f26cd31bf34307acb6df11ecc563f9f6c8d651d637021f66b4c9e8d`; `E7-B2-s2` `fa862e8187b41d5b4e596d4999515b0db8e1196d5eca5a06973e1482cbd89e0a`; `E5-magnitude-B2-s2` `fa862e8187b41d5b4e596d4999515b0db8e1196d5eca5a06973e1482cbd89e0a`.
- **The comparison session** (notebook B of `SESSIONS_2026-12-25_analyses.md`) ran on 2026-12-25 at `d1f68a7`, every step
  ok: comparisons 2.1 min, without C4 1.3, tables 0.2, metrics per centre 0.1, their tables 0.2. Summary lines: `external:
  28 of 28 runs found`, `external: exit 0`, `Outcome: all steps ok`. The zip's SHA-256 is
  `f7b644e4804dc57073cdbccb89f93d4f356a5e3224b0ed2ea7d8939028c000c1`. Committed unchanged (`7df695e`, 156 files, each equal to the
  zip's byte for byte):

| Folder | Files | CSV rows | SHA-256 |
|---|---|---|---|
| `results/comparisons_external/` | 77: 38 `comparison.csv`, 38 `comparison_intervals.json`, `choices.json` | 433 | `choices.json` `63683c1a08d546fcaae1675f4a9754ddbb23fa65ba8aaf735e361ad189a654c1` |
| `results/comparisons_external_noC4/` | 77, the same names | 433 | `choices.json` `00774edbcd822ad4453fce6fa9b8984463b380b5785a7ee2ca381120202fb12c` |
| `results/exploratory/polypgen_centres/` | 2 | 924 and 8 | `values.csv` `e60daf5707161a902c54079d09b1aff94ab66e8ed9300debf1f7aa867b15ec43`; `groups.csv` `35245934b48889ce68b2a1f0e5f40a974447bf03a2458d922dde4b98c73088c4` |

- **Its pass criteria** (by names, statuses and counts; no value read): both folders are written, from 10,000 draws at
  seed 0. The 28 registered arms are all there: E0 and 17 arms are compared, and the ten whose weights were never saved are named
  in `not_scored_externally`. `incomplete` names two arms read at seed 0 only, `E3:w8` and `E5:activation@B3` (the futility
  stop). Nothing is "not estimable" in the comparisons. The primary endpoints are in `E7_vs_best_seed0/B2`, with the
  three-seed rows in `E7_vs_best_3seed/B2`. The images are 6,304 and, without C4, 2,383, as S1 printed.
- **Metrics per centre** (exploratory): the log says `whole set: 112 values of 28 models compared with the committed rows,
  largest difference 0`. The seven groups' images add up to 6,304. Two of the 32 measures (four in each of eight groups) are marked
  "not estimable", for all 28 models: C3's balanced accuracy (no negatives; the recall is given in its place), and the
  interval of C5's balanced accuracy (undefined in more than 1% of the draws: few negatives).
- **The summaries were rebuilt** from the repository and equal those of the session in content: `all_rows.csv` (24,029 rows),
  `by_arm.csv` (20,977 rows), `VERDICTS.md`, `numbers.tex` and the tables. The two tables per centre and the one without
  C4 have no empty cell. The verdicts still wait for RC-C1 (it ran on 2026-12-27; RC-C1 section 6).
- **Its run report**, not committed on 2026-12-25, is in since 2026-12-27 (`b27fe63`), unchanged:
  `docs/runs/reports/run_report_RC-X2S.md` (`622aca69582dbb3f9ef66ee2985dcb587b5aa9852d7bcc5f7df468bbb27bdd23`).
- Anything unusual: nothing reported.
