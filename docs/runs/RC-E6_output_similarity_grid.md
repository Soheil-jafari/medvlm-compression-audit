# Run card RC-E6: output-similarity layer pruning (E6), B1-B3, seed 0; seeds 1, 2 at B2 if it is the comparator

## 1. What and why

- **Seeds (seed plan, pre-registration section 11 item 12, Soheil and Amir, 2026-11-08):** every run is seed 0 (exploratory), except if E6 is the **comparator** (validation, seed 0, B2; pre-registration section 5, `scripts/choose_comparator.py`): then E6 at B2 also runs seeds 1 and 2 (main tier), only if the futility rule does not stop the study. The plan refuses a seed 1 or 2 session otherwise. This replaces the seed counts written below.
- Stage: S09
- Experiments: E6 (layers only, scored once and removed in one shot; D07 deviation), budget B2 with seeds 0, 1, 2, and B1 and B3 with seed 0 only (the trend, pre-registration section 11 item 11; decided 2026-11-06). The cell of a seed 1 or 2 session runs B2 only
- Runs: 9. Each run is scored on the **validation** split and on the **test** split
  (compression runs come after the freeze, so the test split is open), and timed with the
  budget protocol.
- Purpose: the pruning arms of the audit at every budget, with the shared recovery.
- Status: `ready` (2026-11-20) for seed 0: every requirement of section 2 is met (RC-G2 read: `docs/results/GATE2.md`). The B2 runs are RC-G2's: with their datasets attached they are skipped and only the two test evaluations run. Seeds 1 and 2 do not run: the futility rule stopped the study after seed 0 (`results/seed_plan/comparator_B2.json`; the plan refuses them)

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- The pre-registration is frozen (`preregistration.frozen_on` set); the stage scripts refuse
  compression runs before that.
- RC-E2 done for the seeds you run, RC-B0 done and B1 to B3 set from it (D07 section 4).
- D07 section 1 answered (how a unit is switched off while scored) and
  `pruning.clinical.ablation_method` set.
- RC-G2 read (the Gate 2 pilot runs first; it does not stop this card).
- `training.steps`, `training.data_subset` (and so the recovery length), `evaluation.max_new_tokens`,
  `inputs.image_longest_side` and `budgets.measurement.hardware` are set.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and Kvasir-SEG, the private RC-D1 outputs, the teacher cache and the E2 adapters attached as
private datasets. Nothing from those goes into the repository.

Runtime: the scoring of a (criterion, seed) is done once and reused for all three budgets; each
budget then needs a footprint search, a recovery training and two evaluation passes. The agent
fills in the estimate when it sets the card to `ready` (from the RC-M1 and RC-E2 speeds); until
then any number is a guess. Every run is independent: split the runs over sessions and team
members freely.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** card owner Amir; seed 0: B2 in RC-G2 (Soheil), B1 and B3 on account 3 (Soheil); seeds 1 and 2 only if E6 is the comparator: seed 1 Soheil on account 3 (lent by Farzan), seed 2 Amir.
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; E2 seed<k> adapter; teacher cache.
  Seed 0 also attaches the pruned models of RC-G2 (one dataset per RC-G2 session since 2026-11-16: `g2-b2-seed0-pruned-s1` E5 magnitude and activation, `-s2` E5 taylor and E6, `-s4` E7; each model is found by its manifest): its B2 runs are then not run again, only their test evaluation.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-E6"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-E6 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - run E6 B1 seed<k>
  - test evaluation E6 B1 seed<k>
  - run E6 B2 seed<k>
  - test evaluation E6 B2 seed<k>
  - run E6 B3 seed<k>
  - test evaluation E6 B3 seed<k>
- **Hand-offs it writes** (each folder under `/kaggle/working/handoff/` becomes ONE private dataset, shared with the team only; manifest with SHA-256, commit, config hash, experiment, seed, budget): `E6_seed<k>_pruned`, `E6_seed<k>_outcomes`.
- **Results to commit:** the copies under `/kaggle/working/results_to_commit/` (`docs/team_setup.md`).
- **Session limits:** a T4 x2 session counts **once** against the weekly quota (measured 2026-10-19: a 17-minute T4 x2 session used 16 minutes). The session time limit is unknown here (TODO: the team checks on Kaggle). A training run saves its state every 50 updates and continues from it in a new session (`docs/team_setup.md`, "If a session stops").

## 3. Commands

One cell (Kaggle settings and inputs of section 2b; **Save Version -> Save & Run All**). It finds the shared data and the attached hand-offs by their manifests (`scripts/find_inputs.py`), stops with a clear message if the shared data are missing, and runs the steps of section 2b with `scripts/run_card.py`, which also checks that every hand-off the card reads is there. Then it writes the hand-offs under `/kaggle/working/handoff/` and the files to commit under `/kaggle/working/results_to_commit/`.

```bash
%%bash
SEED=0   # this session's seed: 0, 1 or 2 (section 2b says who runs which)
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
python scripts/run_card.py --card RC-E6 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-E6_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs score (04), remove and recover (05), evaluate (06) and benchmark (07)
and stops at the first stage that fails; a repeated command reuses existing scores. If a stage
stops with "configuration incomplete", tell the agent through the inbox instead of filling a
setting in. Pruned models go to `checkpoints/` and per-probe answers to `outputs/` (never
committed): keep both as private datasets, the paired comparisons of S11 need the
`outcomes*.npz` files.

## 4. What to commit back

For every run (`<run>` = `E6`):

- `results/<run>/<budget>/seed<k>/metrics.csv`, `metrics_test.csv`, `efficiency.csv`,
  `efficiency_setup.json`, `removal.json` and `budget_search.csv`
- `results/<run>/nobudget/seed<k>/unit_scores.csv`, `unit_scores.settings.json` and
  `metrics.csv` (numbers per unit and the scoring settings, no images; a later run reuses the
  scores only when the settings file matches)
- This card with section 6 filled.

Check before committing: `git status` shows no images, adapters, checkpoints or
`outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Budget met | `budget_within_tolerance` in `metrics.csv` | 1 (a run outside the 3 % band is reported and marked, never hidden or re-tuned) |
| Weights really removed | `parameters_after` < `parameters_before` | always |
| Identical recovery | `recovery_fingerprint` in `removal.json` | the same for every run of every pruning arm |
| Protected layers kept | `removal.json` | no unit of a whole protected layer (first 2, last 1) |

## 6. Run report (filled by the person who ran it)

- Run by / date / seeds and budgets run:
- Commit actually used:
- Hardware and library versions (`pip freeze | grep -E "torch|transformers|peft"`):
- Per run: wall time of scoring / search / recovery / evaluation, peak GPU memory:
- Names of the private datasets with the pruned models and `outcomes*.npz` files:
- Anything unusual (errors, retries, changed settings):

**Seed-0 B2 test evaluations, received 2026-11-23 (account 3, commit ba77598, 2026-11-21;
committed unchanged, SHA-256 checked; no test number is read in this record).** The run was
skipped (stages 05-07 committed from RC-G2); `results/E6/B2/seed0/metrics_test.csv` and
`metrics_test_unfiltered.csv` (about 30 and 49 min). 12 fewer rows than E5 magnitude's: empty
reliability bins. Report `docs/runs/reports/run_report_RC-E6_seed0_test.md`; outcome bundle
`E6_seed0_outcomes`.

**G8: E6 at B3, seed 0 (commit 7fa9690; received 2026-11-29, committed unchanged, SHA-256
checked; no test number read).** All steps ok: run 112.1 min, test 24.8 min, unfiltered test
39.8 min. 10 files under `results/E6/B3/seed0/` (`metrics.csv` 113 rows; both test files 98 rows:
fewer reliability bins than B2, the same metric names otherwise). 16 whole decoder layers (2-9,
16-19, 22, 23, 25, 26; none protected), all from E6's committed scores; search footprint 5,137,082,528,
benchmark peak 5,138,684,064, inside the band on both measures; the shared recovery fingerprint;
level check -0.08 %; non-finite steps 22, 30, 58, 106, 117 skipped, and updates 1-3 for the scale
alone (addendum to the note of 2026-11-26). Hand-off `E6_seed0_B3_outcomes` (dataset
`e6-b3-seed0`). Report `docs/runs/reports/run_report_RC-E6_seed0_B3.md`.

**G7: E6 at B1, seed 0 (commit 10d5414; received 2026-12-05, committed unchanged, SHA-256
checked; no test number read).** All steps ok: run 136.4 min, test 32.4 min, unfiltered test
51.5 min. 10 files under `results/E6/B1/seed0/` (`metrics.csv` 134 rows; both test files 119
rows). 5 whole decoder layers (2-6; none protected), all from E6's committed scores; search
footprint 6,837,343,904, benchmark peak 6,836,995,232, inside the band on both measures; the shared
recovery fingerprint; level check -0.08 %; non-finite steps 22, 30, 58, 106, 117 skipped, and
updates 1 and 2 for the scale alone (addendum to the note of 2026-11-26). Hand-off
`E6_seed0_B1_outcomes` (dataset `e6-b1-seed0`). Report
`docs/runs/reports/run_report_RC-E6_seed0_B1.md`.

