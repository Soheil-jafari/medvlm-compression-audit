# Run card RC-EX1: exploratory analyses A and B from the saved outcomes (CPU)

## 1. What and why

- Stage: after Gate 2 (pre-registration section 10, amendment of 2026-11-20;
  `docs/decisions/exploratory_additions_2026-11-20.md`)
- Experiments: every arm with saved per-probe outcomes; exploratory, outside H1-H4, no verdicts,
  no multiplicity correction
- Purpose: **A** silent collapse and re-calibration cost (plain answers against the operating
  point, the threshold refitted on 8 ... 128 validation images, the lesion-mask audit at the
  operating threshold); **B** what each method forgets (flips against E2 seed 0, their overlap,
  the compression-identified exemplars). It reruns from scratch as arms arrive.
- Status: `done` (2026-12-27, section 5), with every arm's outcomes; the lists of missing outcomes in section 2 are
  the state before the runs named there.

## 2. Requirements: the outcomes

The analysis reads `outcomes.npz` (validation), `outcomes_test.npz`, `outcomes_test_unfiltered.npz`
and `audit_<split>.npz` from every attached dataset whose path ends in
`<ID>[/<variant>]/<budget>/seed<k>/`: the outcome hand-offs (`*_outcomes`) and the output folders
of earlier notebook versions (Kaggle keeps `/kaggle/working/` of a saved version). The evaluation
saves the mask audit's margins from 2026-11-20 on; for runs evaluated before, `save_outcomes.py
--audit-only` adds them (GPU, section 3b), and `save_outcomes.py` without `--audit-only` scores a
split again where its outcomes were not kept. Both write to `outputs/rescored/<run>/`, beside the
attached (read-only) outcomes, and never a results file; an audit rerun that does not reproduce
the saved flips writes nothing.

| Arm | Validation outcomes | Test outcomes (filtered, unfiltered) | Audit margins | How to complete |
|---|---|---|---|---|
| E0 | RC-E0b's version output, if kept | RC-R1 (`E0_test_outcomes`) | no | RC-R1 saves them; validation: audit-only rerun |
| E1 seed 0 | RC-E1's version output, if kept (seed 1's were lost) | RC-R1 (`E1_test_outcomes`, added 2026-11-20) | no | as E0 |
| E2 seed 0 | RC-E2's version output (`outputs/E2/nobudget/seed0/`) | RC-R1 (`E2_test_outcomes`) | no | as E0; **B needs E2's test outcomes** |
| E3 `w4`, `w8`, `w8a8` | `E3_seed0_outcomes` | `E3_seed0_outcomes` | no | audit-only reruns (val, test, unfiltered) |
| E9 | RC-E9's outputs dataset | the same | no | audit-only reruns (two T4s) |
| E10 | RC-E10's version output, if kept | not yet evaluated | no | its test evaluation saves them |
| E5 magnitude / activation / Taylor, E6, E7 at B2 | the RC-G2 sessions' version outputs, if kept (see below) | E5: two bundles both named `E5_seed0_outcomes` (magnitude and activation; Taylor), `E6_seed0_outcomes`; E7: RC-E7 running (Amir) | test: yes (evaluated at 2ecf302 or later); validation: no | section 3b: the validation pass only where `outcomes.npz` was not kept |
| E5R at B2 | its resume (RC-G2 cell (b)) writes it | section 3c | yes (new code) | section 3c, attach `g2-b2-seed0-pruned-s5` |
| E7U at B2 | the version output of RC-G2 cell (c), 2026-11-20, if kept | section 3c | yes (new code) | section 3c, attach `g2-b2-seed0-pruned-s5b` |
| E3 `awq_w4` | its run (RC-E3) | its run | yes (new code) | - |
| E4, E8, E10Q, A1-A6 | not run yet | not run yet | yes when they run | - |

### 2b. Which arrays each arm's outcome files hold (2026-12-18, names only)

The evaluation writes up to 17 arrays on an internal split, in four groups:

| Group | Arrays | Written from |
|---|---|---|
| P (7) | `probe_sample_ids`, `probe_findings`, `probe_truth`, `probe_yes`, `probe_margin`, `probe_area`, `probe_has_mask` | the start |
| O (2) | `probe_yes_op`, `probe_op_threshold` | `73efbc4` (2026-11-07, the operating point) |
| A (5) | `audit_sample_ids`, `audit_findings`, `audit_original_yes`, `audit_lesion_flip`, `audit_random_flip` | the start (suite `image_reliance`) |
| M (3) | `audit_original_margin`, `audit_lesion_margin`, `audit_random_margin` | `2ecf302` (2026-11-20, the exploratory additions) |

No file holds `probe_yes_blank` (the blank-image suite is not in `configs/base.yaml`'s suites and no
experiment config adds it) or the cluster and centre arrays (PolypGen only). **Sources:** the
hand-off manifests list files and their SHA-256, not the arrays inside, so no row below comes from
a manifest. "Seen" means the research lead listed the array names of the downloaded files
(2026-12-18, no values read); "inferred" means from the commit the run used (its run report or
card) and the evaluation code at that commit (`git merge-base --is-ancestor` against `73efbc4` and
`2ecf302`; every arm uses the base suites).

| Arm (seed 0 unless named) | Validation | Filtered test | Unfiltered test | Source |
|---|---|---|---|---|
| E0 | P O A M (RC-R1, `a304754`, in `r1-e0-test-outcomes`) | P O A M (`a304754`) | P O A M (`a304754`) | inferred |
| E1 | P O A M (PS1) | P O A M (RC-R1, `be4a28b`) | P O A M (`be4a28b`) | inferred |
| E2 | P O A M (PS1) | P O A M (RC-R1, `be4a28b`) | P O A M (`be4a28b`) | inferred |
| E2 seeds 1, 2 | P O A M (`f305149`) | P O A M | P O A M | inferred |
| E3 `w4`, `w8`, `w8a8` | **P O A (14)** (`14f69c9`, 2026-11-15); M in `audit_val.npz` (PC3) | **P O A (14)**; M in `audit_test.npz` (PC3) | **P O A (14)**; M in `audit_test_unfiltered.npz` (PC3) | inferred |
| E3 `awq_w4` | P O A M (received 2026-11-24) | P O A M | P O A M | inferred |
| E4 | P O A M (evaluated 2026-12-17 at `97499b4`, after `2ecf302`; `alexbd79/e4-seed0-outcomes`) | idem | idem | inferred |
| E5 magnitude, activation, Taylor at B2 | P O A M (`fbr-registered-val-outcomes`; Taylor: PC1) | P O A M (`2ecf302`; Taylor `ba77598`) | P O A M | inferred |
| E5 magnitude B2 seeds 1, 2 | P O A M (`7f8fd39`) | P O A M | P O A M | inferred |
| E5R, E7U at B2 | P O A M (PC1) | P O A M (RC-EX1 section 3c, re-packed by X3c) | P O A M | inferred |
| E6 at B2 | P O A M (PC1) | P O A M (`ba77598`) | P O A M | inferred |
| E7 at B2 | P O A M (`fbr-registered-val-outcomes`) | **P O A M (17)** | **P O A M (17)** | test files seen (`stamir/e7-b2`, 2026-11-22, `ba77598`); validation inferred |
| E7 B2 seeds 1, 2 | P O A M (`7f8fd39`) | P O A M | P O A M | inferred |
| B1 / B3 grid (E5 x 3, E6, E7) | P O A M (`a304754` to `10d5414`, 2026-11-24 to 2026-12-03) | P O A M | P O A M | inferred |
| E8 at B1, B2, B3 | P O A M (`e4d9b3d`, `7fa9690`) | P O A M | P O A M | inferred |
| A1-A6 | P O A M (`7fa9690` to `a6741a3`) | P O A M | P O A M | inferred |
| E9 | **P O A (14)** (`74104b4`, 2026-11-15); M in `audit_val.npz` (PA1) | **P O A (14)**; M in `audit_test.npz` (PA1) | **P O A (14)**; M in `audit_test_unfiltered.npz` (PA1) | seen (the files of RC-E9's version of 2026-11-15) |
| E10 | P O A M (PS2) | P O A M (X1, 2026-12-06) | P O A M | inferred |
| E10Q | P O A M (`b82fbf9`) | P O A M | P O A M | inferred |

The first validation outcomes of the B2 arms (RC-G2 sessions, `4f54655` to `2e795a9`, 2026-11-16
to 2026-11-20) were P O A without M; the validation passes named above replaced them and are the
ones RC-EX1 reads. Only E3 (`w4`, `w8`, `w8a8`) and E9 predate the margins in every split, and both
have their margins in separate audit files. How the non-finite sensitivity treats an arm without
them: `docs/decisions/audit_nonfinite_2026-11-25.md`, addendum of 2026-12-18.

## 3. Commands

### 3a. The CPU analysis (Kaggle CPU notebook, any account)

Attach every outcome dataset you have (section 2); the shared data are not needed. About
20-40 min for a dozen arms (an estimate: 1,000 draws per n and 10,000 bootstrap resamples per
quantity). Send `/kaggle/working/exploratory.zip` (the CSV files and `SUMMARY.md`).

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
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps   # CPU: no torch needed
python scripts/exploratory_analysis.py --outcomes /kaggle/input 2>&1 | tee /kaggle/working/exploratory.txt
echo "exit code: ${PIPESTATUS[0]}"
cat results/exploratory/SUMMARY.md
cd /kaggle/working && rm -f exploratory.zip && (cd medvlm-compression-audit && zip -qr /kaggle/working/exploratory.zip results/exploratory)
```

### 3b. Completing the outcomes of the B2 pruning arms (GPU, one T4)

Attach `medcompress-data`, `e2-seed0-adapter`, the arm's pruned dataset(s) and its outcomes
dataset from the B2 test evaluation (so the audit rerun is checked against the saved flips).
Estimate: about 1 h per arm (validation in full about 0.6 h, two audit-only passes about 10 min
each); split the arms over accounts by where their datasets are. Drop the validation line for an
arm whose `outcomes.npz` you still have. Save `/kaggle/working/outputs/rescored/` as a private
dataset.
The log prints "largest difference" against the committed rows (expected about 0) and "audit
flips equal the saved ones" for every audit.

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
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
# one line per run: its arguments; the validation pass in full only where its outcomes.npz was
# not kept (it then saves the audit margins too), the test splits audit-only
for SPEC in "E5 --variant magnitude --budget B2" "E5 --variant activation --budget B2" \
            "E5 --variant taylor --budget B2" "E6 --budget B2" "E7 --budget B2"; do
  python scripts/save_outcomes.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=val 2>&1 | tee -a /kaggle/working/save_outcomes.txt
  for SPLIT in test test_unfiltered; do
    python scripts/save_outcomes.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
      -o evaluation.split=$SPLIT --audit-only 2>&1 | tee -a /kaggle/working/save_outcomes.txt
  done
done
grep -E "wrote|largest difference|audit flips|STOP|Error" /kaggle/working/save_outcomes.txt
```

**Which B2 validation outcomes exist (2026-11-23).** No RC-G2 session wrote an outcomes
hand-off (its only hand-offs are the pruned models), and the B2 test bundles hold the test
splits only (4 files for magnitude and activation, 2 for Taylor, 2 for E6). So each B2 arm's
validation `outcomes.npz` exists only in the saved version of the RC-G2 notebook that ran its
stage 06, at `/kaggle/working/outputs/<run>/outcomes.npz`, if that version's output was kept.
The agent cannot see Kaggle outputs; the owner checks the Output tab of each:

| Run | Notebook version (stage 06) | Path in its output |
|---|---|---|
| E5 magnitude | Soheil, RC-G2 session 1 resume, 2026-11-19 (commit 2e795a9); not the 2026-11-16 version (old design) | `outputs/E5/magnitude/B2/seed0/outcomes.npz` |
| E5 activation | Soheil, RC-G2 session 1 new, the same notebook version | `outputs/E5/activation/B2/seed0/outcomes.npz` |
| E5 Taylor, E6 | account 3, RC-G2 session 2, 2026-11-19 (commit 3aa4ecb) | `outputs/E5/taylor/B2/seed0/`, `outputs/E6/B2/seed0/` |
| E7 | Amir, RC-G2 session 4, 2026-11-19 (commit 2e795a9) | `outputs/E7/B2/seed0/outcomes.npz` |
| E7U | RC-G2 cell (c), 2026-11-20 (commit 2e795a9) | `outputs/E7U/B2/seed0/outcomes.npz` |
| E5R | not yet: its resume writes it | - |

Where the file is there, add that notebook's output as an input of the analysis notebook and drop
that run's validation line from the cell of section 3b; where it is not, keep the line. The GPU
part of section 3b is unchanged. Its audit-only test lines are not needed for an arm whose test
evaluation ran at 2ecf302 or later (E5's three criteria and E6: their `outcomes_test*.npz` already
hold the audit margins); drop them there to save about 20 min per arm. An attached old-design
`outcomes.npz` (the 2026-11-16 version of session 1) would differ from the 2026-11-19 one for
the same run: the analysis then stops and names both files, rather than picking one.

**Outcome bundles with the same name.** Two sessions of RC-E5 both wrote `E5_seed0_outcomes`
(Soheil: magnitude and activation; account 3: Taylor). Attach both datasets: the analysis keys
every outcome file by its run path inside the bundle (`E5/<criterion>/B2/seed0/...`), never by the
bundle's name, so both are read. A run found twice is kept once when the copies are byte for
byte the same, and stops the analysis when they differ. From 2026-11-23 a session that runs a
chosen subset names its bundles by it (`E5_seed0_magnitude_activation_B2_outcomes`,
`E7_seed0_B2_outcomes`, ...), so new bundles no longer share names.

### 3c. Test evaluations of E5R and E7U at B2 (GPU, one T4; 2026-11-23)

Both arms are exploratory (B2, seed 0). Their test outcomes are saved with the audit margins. The
cells copy the new `metrics_test*.csv` into `results_to_commit/`. Save
`/kaggle/working/outputs/` as a private dataset afterwards (`e5r-b2-test-outcomes`,
`e7u-b2-test-outcomes`); send `results_to_commit/` and the log. (2026-12-08: no log shows these
datasets; they are made now as outcome hand-offs of the test files, re-packed from the section 3c
notebook versions' output and checked against the committed rows: cell X3c of
`SESSIONS_2026-12-06_seed0_completion.md`.)

(i) **E5R** (any account). 2026-11-24: E5R's resume is committed (validation and benchmark), so the
`run_card.py --card RC-G2 --only E5R` line now only verifies and skips; keep it or drop it, and
the cell takes about 1.6 h. Attach `medcompress-data`, `e2-seed0-adapter`, `e0-teacher-cache` (the
card's resume asks for it) and `g2-b2-seed0-pruned-s5`. E5R's validation (stage 06) and benchmark
(stage 07) have not run, and the test evaluation needs its validation operating point, so the cell
runs RC-G2 cell (b)'s resume first. Estimate about 2.3 h (an estimate: validation 0.53 h and the
benchmark about 10 min as in RC-G2, then the two test passes about 32 and 50 min, plus setup).

```bash
{setup}
python scripts/run_card.py --card RC-G2 --only E5R --out /kaggle/working/resume 2>&1 | tee /kaggle/working/rc_ex1_e5r.txt
echo "resume exit code: ${{PIPESTATUS[0]}}"
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
for SPLIT in test test_unfiltered; do
  python scripts/06_evaluate.py --exp E5R --budget B2 --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=$SPLIT 2>&1 | tee -a /kaggle/working/rc_ex1_e5r.txt
  echo "$SPLIT exit code: ${{PIPESTATUS[0]}}"
done
mkdir -p /kaggle/working/results_to_commit/results/E5R/B2/seed0
cp results/E5R/B2/seed0/metrics_test*.csv /kaggle/working/results_to_commit/results/E5R/B2/seed0/
ls -l /kaggle/working/resume/results_to_commit/results/E5R/B2/seed0/ /kaggle/working/outputs/E5R/B2/seed0/
```

(ii) **E7U** (any account). Attach `medcompress-data`, `e2-seed0-adapter` and
`g2-b2-seed0-pruned-s5b`. E7U's validation rows are committed (2026-11-23). Estimate about 1.6 h
(the two test passes, about 32 and 50 min, plus setup; an estimate).

```bash
{setup}
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
for SPLIT in test test_unfiltered; do
  python scripts/06_evaluate.py --exp E7U --budget B2 --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=$SPLIT 2>&1 | tee -a /kaggle/working/rc_ex1_e7u.txt
  echo "$SPLIT exit code: ${{PIPESTATUS[0]}}"
done
mkdir -p /kaggle/working/results_to_commit/results/E7U/B2/seed0
cp results/E7U/B2/seed0/metrics_test*.csv /kaggle/working/results_to_commit/results/E7U/B2/seed0/
ls -l /kaggle/working/outputs/E7U/B2/seed0/
```

### 3d. The first complete CPU pass: cell (c) (2026-11-25)

Run after the notes of 2026-11-25 (non-finite masked images; the native-format readout) are
committed, which they are: the pass writes A, B, the audit's non-finite counts and sensitivity
version, the native readout and the first-token table (`results/exploratory/`), and the training
answer patterns that the native parser is checked against. A Kaggle CPU notebook (any account
that can read the datasets below); Internet on; about 15-30 min (an estimate: the 1,000 draws per
n of A and the 10,000 resamples of B over about 20 runs).

**It can run in one notebook with RC-C1 and RC-FU1: `SESSIONS_2026-12-25_analyses.md`, section 3.**

**Attach** (each found by its path inside the dataset, never by its name; attach everything you
have, a run found twice stops the analysis only if the copies differ):

| Dataset (account) | What it holds |
|---|---|
| `medcompress-data` (Soheil) | the shared data (the training answer patterns) |
| `r1-e0-test-outcomes` (Soheil) | E0: validation and both tests |
| `r1-e1-e2-test-outcomes` (Soheil) | E1 and E2 seed 0: both tests |
| the RC-E3 seed 0 outcomes (`E3_seed0_outcomes`, as saved) | E3 `w4`, `w8`, `w8a8`: validation and both tests |
| `e3-seed0-awq` | E3 `awq_w4`: the quantized model and its outcomes (validation and both tests) |
| RC-E9's outputs dataset (as saved) | E9: validation and both tests |
| the two `E5_seed0_outcomes` datasets (Soheil: magnitude and activation; account 3: Taylor), `E6_seed0_outcomes` (account 3), RC-E7's B2 test outcomes (Amir) | the B2 tests of E5 x 3, E6, E7 |
| `e5r-b2-test-outcomes`, `e7u-b2-test-outcomes` (cell X3c of the 2026-12-06 completion page, 2026-12-08) | E5R and E7U: both tests (E5R's validation: PC1's passes) |
| `e5-act-b1-seed0` (G3), `e7-b1-seed0` (G9: its outcomes bundle) | E5 activation and E7 at B1: validation and both tests |
| the RC-G2 notebook versions' outputs (Soheil, account 3, Amir), where kept | the B2 arms' validation `outcomes.npz` (section 3b's table) |
| any `fbr-probe-answers-*` (FBR cell (i)) | decoded probe answers: the native readout and the first tokens |
| `stamir/e8-b1-seed0`, `stamir/e8-b2-seed0`, `stamir/e8-b3-seed0` (2026-12-11) | E8 at B1, B2 and B3: the outcomes hand-off (3 files each by the run reports) |
| `stamir/e10q-seed0`; `e10-seed0-outcomes` (Soheil, cell X1b) | E10Q: validation and both tests; E10: both tests |
| `fbr-registered-val-outcomes` (FBR cell (v-a)) | validation of E5 magnitude, E5 activation and E7 at B2 |
| `ex1-passes-soheil-a` (PS1), `ex1-passes-soheil-e10` (PS2) | validation of E1, E2 and E10; decoded tests of E1, E2, E7 B1, E7 B3 and E10 |
| `stamir/ex1-passes-amir-teacher` (PA1), `stamir/ex1-passes-amir-e8` (PA2), `stamir/ex1-passes-amir-e10q` (PA3) | E9's audit margins (all three splits); decoded tests of E0, E9, E7 B2, E8 B2 and E10Q |
| `stamir/ex1-passes-e8-b1`, `stamir/ex1-passes-e8-b3` (notebook A) | decoded tests of E8 at B1 and B3 |
| `alexbd79/ex1-passes-acc3-b2a` (PC1), `alexbd79/ex1-passes-acc3-b2b` (PC2; recovered on 2026-12-27 from `alexbd79/notebook0c08deaf28/6`), `alexbd79/ex1-passes-acc3-e3` (PC3) | validation of E5 Taylor, E6, E7U and E5R at B2; audit margins of E3 `w4`, `w8`, `w8a8`; decoded tests of E5R, E7U, E5 x 3 and E6 at B2, and E3 x 4 |
| `alexbd79/ex1-passes-acc3-e4` (PS3, account 3 since 2026-12-18; was `ex1-passes-soheil-e4`; made by `alexbd79/notebook757f767fda/1`, 2026-12-19, commit `45bbbe9`; settled 2026-12-25) | decoded tests of E4 |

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
DATA=$(python scripts/find_inputs.py data) || exit 1
python scripts/native_answer_patterns.py --data-root "$DATA" 2>&1 | tee /kaggle/working/native_patterns.txt
python scripts/exploratory_analysis.py --outcomes /kaggle/input 2>&1 | tee /kaggle/working/exploratory.txt
echo "exit code: ${PIPESTATUS[0]}"
cd /kaggle/working/medvlm-compression-audit && zip -qr /kaggle/working/exploratory.zip results/exploratory
ls -l /kaggle/working/exploratory.zip
```

Send `exploratory.zip` and both logs. `SUMMARY.md` lists every run found, what is missing and
why. If the pattern step prints "MORE THAN 5% UNPARSED", the native readout waits for the
research lead (note of 2026-11-25).

**2026-11-29:** the first pattern check stopped (44.9 % unparsed). Until the final parser is
recorded, this pass writes the first-token table but **not** the native readout (blocked in
code). The check itself is cell (3f).

#### (3f) The presence-question check (2026-11-29; CPU, minutes)

A Kaggle CPU notebook, any account with `medcompress-data`; Internet on; about 5-10 min (an
estimate). Training answers only; no model, no evaluation output.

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
DATA=$(python scripts/find_inputs.py data) || exit 1
python scripts/native_answer_patterns.py --data-root "$DATA" 2>&1 | tee /kaggle/working/native_patterns.txt
echo "exit code: ${PIPESTATUS[0]}"
cd /kaggle/working/medvlm-compression-audit && zip -qr /kaggle/working/native_patterns.zip results/exploratory/native_*.csv
ls -l /kaggle/working/native_patterns.zip
```

Send `native_patterns.txt` and `native_patterns.zip` (phrases and counts only). The log ends
with "PRESENCE SET UNPARSED x % <= 5 %" (the supported candidate rules can then be recorded) or
"> 5 %" (the remaining four-word patterns are listed above it); exit code 3 means fewer than 200
presence answers (stop and report).

**Done 2026-12-02** (at 45884b9; data commit 4038a6bb): presence set 4,531 answers, candidate
0.4 % unparsed (passed); generic presence set 1.3 %. The zip was not written: the cell's `echo`
line ended in a stray quote, so bash stopped there after the check (fixed 2026-12-03). The final
parser is recorded (addition of 2026-12-02 to the note of 2026-11-25); cell (3g) reruns this
check with it.

#### (3g) The native readout on validation, and the check with the final parser (2026-12-03; CPU)

A Kaggle **CPU** notebook on **account 3** (it holds `fbr-probe-answers-acc3`); Internet on; the
Kaggle Secrets are not needed. Attach **D** `medcompress-data` and `fbr-probe-answers-acc3`.
About 10-15 min (an estimate: the check took minutes; the readout reads 8 small files). Nothing to
save as a dataset: send the zip.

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
DATA=$(python scripts/find_inputs.py data) || exit 1
ls -d /kaggle/input/*/ /kaggle/input/datasets/*/*/ 2>/dev/null   # the attached datasets
python scripts/native_answer_patterns.py --data-root "$DATA" 2>&1 | tee /kaggle/working/native_patterns.txt
echo "check exit code: ${PIPESTATUS[0]}"
python scripts/native_readout_val.py --answers /kaggle/input 2>&1 | tee /kaggle/working/native_readout_val.txt
echo "readout exit code: ${PIPESTATUS[0]}"
cd /kaggle/working/medvlm-compression-audit && zip -qr /kaggle/working/native_readout_val.zip \
  results/exploratory/native_*.csv results/exploratory/native_readout_val \
  /kaggle/working/native_patterns.txt /kaggle/working/native_readout_val.txt
ls -l /kaggle/working/native_readout_val.zip
```

Send `native_readout_val.zip` (aggregates, phrases and counts only; no sample id). The check's log
ends with the line `FINAL PARSER (addition of 2026-12-02): presence set unparsed ...; generic
presence set unparsed ...`. The readout prints one row per arm and finding (and macro) for the 8
models, with the native yes-rate, sensitivity, specificity, balanced accuracy and unparsed count,
the pre-registered parser's unparsed count, and the committed plain and operating-point readouts.
It ends with `probes differing from the committed ones: none` (otherwise it names the runs whose
probe counts differ from their committed `metrics.csv`; report them). Exit code 2: no decoded
Answer found (`fbr-probe-answers-acc3` not attached).

**Done 2026-12-08** (account 3; the zip committed unchanged:
`results/exploratory/native_readout_val/` (`native_readout_val.csv` 32 rows, `first_tokens_val.csv`
48 rows, `SUMMARY.md`) and the check's 17 `results/exploratory/native_*.csv` files, which count
training answers; validation only, no sample id). The check repeats 2026-12-02's result with the
final parser (presence set 0.4 % of 4,531 unparsed; generic presence set 0.0 % of 3,962). The
readout ends with "probes differing from the committed ones: none". On validation, seed 0:

- **0 unparsed in every arm** (0 / 681 probes) with the native parser. The pre-registered parser
  leaves 415 of 681 of E2's probes unparsed, and 296-501 for the E5, E6 and E5R arms; E7 and
  E7U leave 0, since their answers are plain yes / no, so their native readout is close to the
  plain one (macro balanced accuracy 0.690 and 0.688 for E7, 0.683 and 0.694 for E7U). This is
  the criterion's format effect, now on the full validation set.
- **Ulcerative colitis is uninformative in the native format already in the uncompressed
  parent.** E2 answers "evidence of ..." to every UC question (native yes-rate 1.000, balanced
  accuracy 0.500); E5 activation, E5 Taylor and E5R do the same, and E5 magnitude nearly (yes-rate
  0.978). A compression effect on UC cannot be measured in that format. The operating-point
  readout is where UC is measurable at all (E2: balanced accuracy 0.611, sensitivity 0.271 at
  specificity 0.951). Wherever the native readout is used, say this plainly; it also bears on
  how the rare-finding deficit is framed, since E2's own UC sensitivity at the operating point is
  low.
- **E6 collapses on oesophagitis in the native format:** it answers "no" almost always
  (sensitivity 0.000, specificity 0.921), an arm-specific format collapse (its operating-point
  readout is also near chance there: balanced accuracy 0.476).
- Macro native balanced accuracy: E2 0.731; E5 magnitude 0.670, activation 0.749, Taylor 0.718;
  E6 0.619; E5R 0.696; E7 0.690; E7U 0.683 (operating point: 0.836; 0.721, 0.784, 0.747; 0.632;
  0.706; 0.744; 0.767). Exploratory, validation only; not a registered readout.

**Still missing for a complete first pass (2026-11-25):**

- validation outcomes of the B2 arms (E5 x 3, E6, E7, E7U) and of E2 and E1, unless the RC-G2,
  RC-E2 and RC-E1 notebook versions kept them (section 3b scores them where not; A's
  re-calibration curve needs them, the operating point does not: the test files carry it);
- audit margins of the runs evaluated before 2026-11-20 (E3 `w4` / `w8` / `w8a8` and E9, all
  splits; the B2 arms' validation): the audit at the operating threshold and the non-finite
  sensitivity mark them "not evaluable" (since 2026-12-18 "not checked", section 2b) until a
  mask-audit-only rerun (section 3b);
- decoded probe answers for the native readout (FBR cell (i) on validation; section 3e for the
  tests);
- the phase-B arms (B1 / B3 grid, E8, A1-A6, E4, E10's tests, E10Q) as their sessions finish;
  PolypGen (blocked).

### 3e. Decoded probe answers on the test splits (GPU; the native readout, note of 2026-11-25)

**2026-12-06:** the remaining 3b and 3e passes are scheduled, with their cells, in
`SESSIONS_2026-12-06_seed0_completion.md`. Decoding needs the saved model: E5 activation at
B1 (in the list of 18 below), the rest of the B1 / B3 grid of E5 and E6, the A-series and E8 at
B1 and B3 saved outcomes only, so they have no decoded test answers unless rerun.

The same pass as FBR cell (i), per run and split, with `--any-split` (the non-finite drop list
applies). Cost (estimates: generation of at most 8 tokens per probe dominates): about 0.25 h for
a model's filtered test and 0.4 h for its unfiltered test, plus about 0.25 h for its validation
(FBR cell (i)); E3 `awq_w4` about three times as long (its kernel); E0 and E9 on both T4s. For
the 18 runs in A today (E0, E1, E2, E3 x 4, E9, E5 x 3, E5R, E6, E7, E7U at B2, E5 activation and
E7 at B1): about 12 GPU h for both tests, about 16 h with validation; split across accounts by
where the models are. Save `/kaggle/working/outputs/` as `fbr-probe-answers-<account>-test`.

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
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
for SPEC in "E5 --variant magnitude --budget B2" "E5 --variant activation --budget B2"; do  # this account's runs
  for SPLIT in test test_unfiltered; do
    python scripts/fbr_probe_answers.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
      --any-split -o evaluation.split=$SPLIT 2>&1 | tee -a /kaggle/working/probe_answers_test.txt
  done
done
grep -E "wrote|Error|STOP" /kaggle/working/probe_answers_test.txt
```

## 4. What to commit back

- `results/exploratory/` (CSV files and `SUMMARY.md`, with `audit_nonfinite.csv`,
  `audit_sensitivity.csv`, `native_readout.csv`, `first_tokens.csv`, `native_answer_patterns*.csv`),
  from `exploratory.zip`.
- Nothing from 3b: it writes outcome files only (keep them as a private dataset).
- From 3c: `results/E5R/B2/seed0/` (stage 06 and 07 files from the resume, `metrics_test.csv`,
  `metrics_test_unfiltered.csv`) and `results/E7U/B2/seed0/metrics_test*.csv`.

## 5. Run report (filled by the person who ran it)

- Run by / date: Soheil, 2026-12-27 (`soheiljafarifard/notebook-a2-exploratory`, CPU)
- Commit: not in the files sent (neither the zip nor the summary names it), to be read from the notebook's `commit:` line. The
  zip holds `polypgen_centres/`, so it is `7df695e` or later; no code changed between that commit and `c68c711`
- Datasets attached: 50 (`exploratory: 50 of 50 datasets found`)
- Anything unusual: nothing reported (`ex1: exit 0`)

**Committed unchanged (`b27fe63`), no value read.** `exploratory.zip` (SHA-256
`9a746904937b1f1e78a2c64afc73a88c00ae158a9bc31c474380d158696dcdd3`) holds 94 files: 80 were committed already and are all
byte-identical, 14 are this analysis's own:

| File | Rows | SHA-256 |
|---|---|---|
| `SUMMARY.md` | | `3e36c1e6912bd1e276f0e81199ede75ca2a2ad92cd63d7274ef7359d573fec1b` |
| `inventory.csv` | 41 | `04a00f30670348e66a606843a75eefa866b1f9d05048db080ec8836781ed2da9` |
| `plain_vs_operating.csv` | 1,640 | `d1637bf7ac62fd77461f2fa2ba198db58f1eaa5e63e54fcf3d59aa326655574d` |
| `recalibration.csv` | 6,888 | `b2bf55725e0224f411bcd64ac3d5eb44ff59ddae91b447f1bc5e4c72dc3cd3a4` |
| `recalibration_summary.csv` | 82 | `deaf1a5e1e6cb7841b086dba7b67b030e4ea789f781ee07e0017f4b45733efef` |
| `mask_audit_operating.csv` | 123 | `3bd734178f1688b5b6b20dd39507bb6a7b174118482d257650e4e658455938cb` |
| `flips.csv` | 3,840 | `ad22f1bcf103392d110ae9df2a56750dd682831df9f6427286b56797b1f5ed40` |
| `jaccard_arms.csv` | 3,120 | `0b7948cdb440e6a61bc25e279bd30a1a3dcc1730de361820b219648030ecd86e` |
| `jaccard_families.csv` | 40 | `a5d1c4557c44dc7e62778dbba404cec65443e322701344ddeac8e4684624cc10` |
| `exemplars.csv` | 40 | `73c97893ab03f0480893387e93f2c8ed9bc7604d6324e50c59db78b753e3d7fd` |
| `audit_nonfinite.csv` | 123 | `04afc57ea82fc0f9be1842141f52c0bfb4eea1b011684bf697367383874e3585` |
| `audit_sensitivity.csv` | 123 | `28554f47ba7a4d66f319bc660fa54d7fa0de9cf81272f4f813e7faecb44ba74b` |
| `native_readout.csv` | 216 | `0eeabc52d099423997d26ad8e29c1b1cb6aee575b7811853cc53c76f7e6e083b` |
| `first_tokens.csv` | 324 | `339c8d5b6a56d90d0bcb208afa6fcad90ea9083d58c643adfa8618e6a10b846e` |

**Section 3c results, received 2026-11-25 (committed unchanged, SHA-256 checked; no test number
read):** E5R `results/E5R/B2/seed0/metrics_test.csv` and `metrics_test_unfiltered.csv` (101 rows
each: E5 magnitude's names less empty reliability bins); E7U `results/E7U/B2/seed0/metrics_test.csv`
and `metrics_test_unfiltered.csv` (119 rows each). Both include the non-finite drop rows.
