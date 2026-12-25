# Run card RC-R1: test-split evaluation of the reference arms E0, E1 and E2

## 1. What and why

- Stage: S11
- Experiments: E0 (seed 0), E1 (**seed 0 only**: seed 1's outputs were lost; E1 is a control outside the 3-seed tier, 2026-11-08) and E2 (seeds 0, 1, 2; seed 0 only after a futility stop, seed plan of 2026-11-08: the plan reads `results/seed_plan/comparator_B2.json`), no budget.
- Runs: 7 evaluations on the **test** split. Nothing is trained.
- Purpose: E0, E1 and E2 are trained and evaluated on the validation split before the
  pre-registration is frozen, while the test split is still locked. Every comparison of the
  paper is on the test split, and E2 is the reference of H1 and of tables T2 and F1 to F5, so
  these three arms need a test-split evaluation after the freeze.
- Status: `ready` (2026-11-24: its smoke passed at ac6310e; `smoke_passed.yaml`). Run cell (b) of
  section 3b. Before: `blocked` (see section 2). Also before any test evaluation (second amendment of
  2026-11-13): the list `results/data/nonfinite_drop.csv` is committed (2026-11-14; RC-CAL0 part
  A: 5 filtered and 8 unfiltered test images, from the student's encoder; every test evaluation
  drops them and refuses without the list); next, RC-SMOKE again for RC-R1
  (removed from `smoke_passed.yaml` until it passes with the drop)

## 2. Requirements

- **Operating point first (2026-11-06):** every test evaluation reads the run's validation
  thresholds (`op_threshold:<f>`) from its committed `metrics.csv` and refuses to run without
  them. E0: its validation again (RC-E0a section 3c, about 0.8 h). E1: from the saved validation
  outcomes on CPU (RC-E1 section 3c), or its validation again (about 0.5 h per seed). E2: its
  own validation pass writes them.

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- The pre-registration is frozen (`preregistration.frozen_on` set); before that the evaluation
  refuses the test split.
- RC-E0b, RC-E1 and RC-E2 done; the E1 and E2 adapters kept as private datasets.

Platform: Kaggle notebook, **2 x T4** for E0 (the 7B teacher, as in RC-E0b), one T4 for E1
and E2, Internet on. Dataset access: your own copy of Kvasir-VQA-x1 and Kvasir-SEG, the private
RC-D1 outputs, and the E1 and E2 adapters attached as private datasets. Nothing from those
goes into the repository.

Runtime: one evaluation pass per run, the same work as the validation evaluation in RC-E0b,
RC-E1 and RC-E2 (the split halves are about the same size). The agent fills in the estimate
from those cards' wall times when it sets this card to `ready`.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** Soheil.
- **Kaggle settings:** GPU T4 x2 (both T4s); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; teacher adapter; E1 seed0 adapter; E1 seed<k> adapter; E1 seed2 adapter; E2 seed0 adapter; E2 seed<k> adapter; E2 seed2 adapter.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-R1"` and `SEED = None` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-R1`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - (2026-11-23) validation E0 (operating point), while E0's committed rows have none
  - test evaluation E0 seed0, then unfiltered test evaluation E0 seed0
  - test evaluation E1 seed0, then unfiltered test evaluation E1 seed0
  - test evaluation E2 seed0, then unfiltered test evaluation E2 seed0

  (Since the futility stop of 2026-11-20 E2 runs at seed 0 only; E1 is seed 0 only since
  2026-11-08. The list printed by `run_card.py --card RC-R1 --dry-run` is the authority.)

  (The unfiltered test is the filtered test with the removed test images added back: the
  sensitivity analysis of D02 amendment 6. Its rows go to `metrics_test_unfiltered.csv`.)
- **Hand-offs it writes** (each folder under `/kaggle/working/handoff/` becomes ONE private dataset, shared with the team only; manifest with SHA-256, commit, config hash, experiment, seed, budget): `E2_test_outcomes`, `E0_test_outcomes`.
- **Results to commit:** the copies under `/kaggle/working/results_to_commit/` (`docs/team_setup.md`).
- **Session limits:** a T4 x2 session counts **once** against the weekly quota (measured 2026-10-19: a 17-minute T4 x2 session used 16 minutes). The session time limit is unknown here (TODO: the team checks on Kaggle). This card uses T4 x2. A training run saves its state every 50 updates and continues from it in a new session (`docs/team_setup.md`, "If a session stops").

## 3. Commands

One cell (Kaggle settings and inputs of section 2b; **Save Version -> Save & Run All**). It finds the shared data and the attached hand-offs by their manifests (`scripts/find_inputs.py`), stops with a clear message if the shared data are missing, and runs the steps of section 2b with `scripts/run_card.py`, which also checks that every hand-off the card reads is there. Then it writes the hand-offs under `/kaggle/working/handoff/` and the files to commit under `/kaggle/working/results_to_commit/`.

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
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/run_card.py --card RC-R1 2>&1 | tee /kaggle/working/run_card_RC-R1.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

If a script stops with "configuration incomplete", tell the agent through the inbox instead of
filling a setting in. Keep `outputs/` (the `outcomes_test.npz` files) as a private dataset: the
paired comparisons (RC-C1) need them.

## 3b. Smoke, then the run (2026-11-23)

RC-R1 blocks analysis B of the exploratory additions (B compares every arm with E2 on the test
splits). Two sessions, in order. The pre-registration is frozen (2026-11-08) and the drop list is
committed (2026-11-14), so only the smoke stands between RC-R1 and its run.

**What the smoke checks that is new: the dropped test images.** Every test evaluation drops the
images of `results/data/nonfinite_drop.csv` before it scores (5 filtered, 8 unfiltered test
images; second amendment of 2026-11-13). The pruned arms' B2 test evaluations already ran through
that code on the student; RC-R1's own paths through it have not run: E0's (the 7B teacher on both
T4s, with the operating point from its own validation pass), E1's and E2's adapters. The smoke
now fails a test stage unless its log reports that it dropped exactly the listed images of its
split (`drop_problem` in `medcompress/smoke.py`), and E2's job also runs the unfiltered test, so
both lists are checked. Without the list the evaluation refuses, as before.

**E0's operating point.** E0's committed validation rows have no `op_threshold:` rows (its
validation outcomes were lost, RC-E0a section 3b, and section 3c has not run), so RC-R1 now starts
with E0's validation pass when they are missing (the same pass as RC-E0a 3c; its rows replace
E0's validation rows, the Gate 1 and `teacher_*` rows stay). E0's test steps then read them.

(a) **Smoke** (Soheil; GPU T4 x2, Internet on). Attach: `medcompress-data`, `e0-teacher-adapter`,
`1-seed0-adapter` (title `e1-seed0-adapter`), `e2-seed0-adapter`. Estimate about 30-45 min (three jobs: E2 filtered and
unfiltered and E1 on one T4 each, then E0's validation and test subsets on both T4s; mostly model
loads; an estimate, not measured for this set). Send `smoke_report.md` and the log; the agent adds
RC-R1 back to `smoke_passed.yaml` when every RC-R1 row passes.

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
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/smoke_cards.py --card RC-R1 2>&1 | tee /kaggle/working/smoke_cards_rc_r1.txt
echo "exit code: ${PIPESTATUS[0]}"
grep -E "dropped|FAILED|PASS|FAIL" /kaggle/working/smoke_cards_rc_r1.txt
```

**Smoke of 2026-11-24 (reported):** "E2 test", "E2 test unfiltered" and "E1 test" passed. "E0
validation and test" stopped at once: no teacher adapter at
`/kaggle/working/smoke/checkpoints/E0/teacher_adapter`; its log linked only the E1 and E2
adapters. Checked here: when `e0-teacher-adapter` (RC-TT1's export, kind `teacher_adapter`) is
attached, the smoke selects it for every RC-R1 job, and the E0 job runs on both T4s (lane
"both"; a test covers both). So the dataset was most likely not attached, and **a rerun of cell
(a) with `e0-teacher-adapter` attached is enough** (the E2 and E1 jobs may run again; they
passed). The smoke now prints for every job the hand-offs it was given and any it lacks ("NOT
ATTACHED: teacher adapter"), so this shows before the job starts. The E1 dataset's name
(`1-seed0-adapter` on Soheil's account) does not matter: it is found by its manifest.

**Smoke rerun of 2026-11-24 at ac6310e, passed:** with `e0-teacher-adapter` attached, all five
stages passed in 22 min (E2 test 1.3 min, E2 unfiltered 1.3, E1 test 1.3, E0 validation 3.8, E0
test 2.7; the 7B on both T4s at 8.50 / 8.12 GiB per load, stage peaks 8.64 / 8.12 GiB; host RSS
peak 15.1 GiB). Every test stage reported dropping exactly the listed images. RC-R1 is in
`smoke_passed.yaml`.

(b) **The run**, after the agent has added RC-R1 to `smoke_passed.yaml` (done 2026-11-24) (Soheil; GPU T4 x2,
Internet on; the same four inputs). Seven steps: E0's validation (operating point), then the
filtered and unfiltered test of E0, E1 seed 0 and E2 seed 0 (seed 0 only: the futility stop).
Estimate about 6 h (an estimate from measured passes: E0's validation took 2,802 s; a student test
pass about 32 min filtered and 50 min unfiltered in the B2 test evaluations; E0's test passes
taken as its validation time scaled the same way): E0 about 2.9 h, E1 and E2 about 1.4 h each,
plus setup. Save `/kaggle/working/handoff/` as one private dataset (`r1-test-outcomes`: the
bundles `E2_test_outcomes`, `E0_test_outcomes`, `E1_test_outcomes`; E0's bundle also holds its new
validation `outcomes.npz`). Send `results_to_commit/` and the run report.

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
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/run_card.py --card RC-R1 2>&1 | tee /kaggle/working/run_card_RC-R1.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

## 4. What to commit back

- `results/E0/nobudget/seed0/metrics.csv` (its validation rows with the operating point;
  2026-11-23), `metrics_test.csv`, `metrics_test_unfiltered.csv`
- `results/E1/nobudget/seed0/` and `results/E2/nobudget/seed0/`: `metrics_test.csv` and
  `metrics_test_unfiltered.csv`
- This card with section 6 filled.

Check before committing: `git status` shows no images, adapters or `outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| All runs evaluated | `metrics_test.csv` and `metrics_test_unfiltered.csv` | 6 files (E0, E1 seed 0, E2 seed 0; 2026-11-23), each with `small_finding_recall` and `lesion_mask_effect`, and `nonfinite_images_dropped` 5 (filtered) and 8 (unfiltered) |
| E0's operating point | `results/E0/nobudget/seed0/metrics.csv` | `op_threshold:<f>` for every finding (its validation pass) |
| Same probes as every arm | `n_probes_scored` | the same number in every file |

## 6. Run report (filled by the person who ran it)

- Run by / date: Soheil; session 1 on 2026-11-24 (17:22 UTC), session 2 (resume) on 2026-11-25.
- Commit actually used: session 1 a304754; session 2 be4a28b.
- Hardware and library versions: 2 x Tesla T4; torch 2.11.0+cu130, transformers 5.19.0, peft
  0.21.2 (both sessions).
- Wall time per run: session 1: E0 validation 46.6 min, E0 test 45.1, E0 unfiltered test 71.1;
  E1 test failed after 1.6 min (the tied 3B student split over both T4s; fixed in be4a28b).
  Session 2: E0's two tests skipped (committed and attached), E1 test 34.5 min, E1 unfiltered
  53.5, E2 test 33.5, E2 unfiltered 53.5 (students on one T4).
- Names of the private datasets with the `outcomes_test.npz` files: `r1-e0-test-outcomes`
  (`E0_test_outcomes`: validation and both tests) and `r1-e1-e2-test-outcomes`
  (`E1_test_outcomes`, `E2_test_outcomes`: both tests each).
- Anything unusual: session 1's E1 failure above; nothing in session 2. Drops 5 and 8 images as
  listed in every test. Committed unchanged (SHA-256, file list and row counts; no test number
  read): E0's four files (2026-11-25, a69677b), then E1's `environment.json`,
  `metrics_test.csv`, `metrics_test_unfiltered.csv` and E2's two test files (119 rows each).
  Reports `docs/runs/reports/run_report_RC-R1_part1.md` and `_part2_resume.md`.
- Status: `done` (2026-11-25).

**Run of 2026-11-24 at a304754 (Soheil), part 1: E0 done, stopped at E1's test** (report
`docs/runs/reports/run_report_RC-R1_part1.md`; committed unchanged, SHA-256 checked; no test
number read). E0 validation 46.6 min, E0 test 45.1 min, E0 unfiltered test 71.1 min (5 and 8
images dropped as listed); hand-off `E0_test_outcomes` (saved as `r1-e0-test-outcomes`).
Committed: `results/E0/nobudget/seed0/metrics.csv` (143 rows: the 109 committed rows kept,
108 with the same value and `evaluation_seconds` new; 34 added, the operating point among them),
`metrics_test.csv`, `metrics_test_unfiltered.csv` (120 rows each), `environment.json`.
`teacher_train_peak_gpu_bytes` (23,504,323,584) is RC-TT1's training peak, carried over
unchanged from the committed row; this evaluation's peak is in the log (16.63 GiB over both
T4s). Not committed: E1's `environment.json` from the failed step (no E1 environment file was
committed before; the rerun writes it). E1's test failed at the embedding (cause and fix below).

**Why E1's test failed (checked 2026-11-25; the research lead's diagnosis confirmed).** RC-R1 is a
2-GPU card, so the runner left both T4s visible to every step (`session_env` sets
`CUDA_VISIBLE_DEVICES=0` only for one-GPU cards). E1's evaluation therefore planned the 3B
student over two GPUs (visual .. layer 13 on GPU 0, layer 14 .. `lm_head` on GPU 1).
Qwen2.5-VL-3B ties `embed_tokens` to `lm_head` (one weight); the planner listed the shared weight
under both modules and put them on different GPUs, so the embedding's weight sat on cuda:1 while
the input ids went to cuda:0 ("index is on cuda:0, ... other tensors on cuda:1"). The 7B teacher
does not tie, so E0 ran. The smoke hid it: its E1 and E2 jobs ran in one-T4 lanes. Of the 2-GPU
cards only RC-R1 mixes the teacher with students (E0a, E0b, E9, TT0, TT1 run the teacher alone).

**Fixes (2026-11-25):**

- **One T4 per student step:** a step can see fewer GPUs than its card (`Step.gpus`); RC-R1 runs
  E0's steps on both T4s and E1's and E2's on `CUDA_VISIBLE_DEVICES=0`, as their validation runs.
- **The loader refuses to split a tied model:** the placement planner finds modules that share a
  weight (`placement.shared_units`) and refuses a plan that puts them on different GPUs, before any
  weight loads (exit code 6, "a tied-embedding model is never split across GPUs").
- **The smoke sees what the card sees:** `smoke.exposure_mismatches` compares each smoke job's
  lane with the GPUs the real card shows that experiment's steps; the smoke prints any difference
  before it runs, and a test keeps the list empty (it names this case: "the smoke shows 2 GPU(s),
  the card [1]" for the old setup).
- **Resume:** E0's validation step is gone (its operating point is committed), and every test step
  is skipped when its results are committed and its outcomes are attached
  (`Step.skip_if_tested`); RC-R1 reads attached outcome hand-offs (an optional need).

(c) **Resume: E1 and E2 only** (Soheil; GPU T4 x2, the card's count, the same quota; E1 and E2 use
one T4 each). Attach `medcompress-data`, `e0-teacher-adapter` (a required input of the card, not
loaded), `1-seed0-adapter`, `e2-seed0-adapter`, `r1-e0-test-outcomes`. Four steps: E1 test and
unfiltered test, E2 test and unfiltered test, about 2.8 h plus setup (an estimate: 32 + 50 min per
student, as the B2 test evaluations). E0's two test steps print "skipped, its results are committed
and its outcomes attached". Save `/kaggle/working/handoff/` as `r1-e1-e2-test-outcomes`
(`E1_test_outcomes`, `E2_test_outcomes`); with `r1-e0-test-outcomes` that is RC-R1's full set for
analysis B. Send `results_to_commit/` and the run report.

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
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/run_card.py --card RC-R1 2>&1 | tee /kaggle/working/run_card_RC-R1_resume.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```
