# Run card RC-A5: definition of the probe effect (A5), KL x B2, seed 0

## 1. What and why

- **Design (amendment of 2026-11-17):** as E7: the global allocation (`pruning.removal.allocation:
  global`), and no unit of layers 0, 1 and 35 is removed (amendment of 2026-11-16).
- **Seeds (seed plan, pre-registration section 11 item 12, Soheil and Amir, 2026-11-08):** seed 0 only, reported as exploratory / descriptive (no confirmatory test); the plan (`scripts/run_card.py`) refuses seeds 1 and 2. This replaces the seed counts written below. A single-seed difference is read against E7's spread over its 3 seeds at B2: smaller than that spread = within run-to-run noise.
- Stage: S10
- Experiment: A5: the per-probe effect defined as the change of the yes/no prediction (KL)
  instead of the drop of the right answer's log-probability (E7).
- Runs: 3 (variant `kl` x seeds 0, 1, 2 at B2); `logprob_drop` is E7 itself and is run only if
  the team decides not to reuse E7, or if the unit set of A5 has to be reduced (see section 2).
  Each run is scored on the **validation** split and on the **test** split (ablations come after
  the freeze, so the test split is open), and timed with the budget protocol.
- Purpose: does the criterion need the right answer, or does any change of the prediction do?
- Status: `ready` for seed 0: the phase-B smoke passed at a304754 (2026-11-25; sessions, cells and estimates in
  `docs/runs/SESSIONS_2026-11-24_seed0_phase_b.md`). Before: `blocked` (see section 2)

- **Both A5 variants run, on layers and KV groups (clarification of 2026-11-13, Soheil and
  Amir; pre-registration section 10):** `logprob_drop` is its own B2 run on seed 0, no longer E7
  (E7 also removes first-order channel groups, so the settings were not identical). It takes E7's
  exact scores of the layers and KV groups of seed 0 (`stage.subset_source`; no scoring of its
  own) and adds about 3 GPU h (1.2 h recovery, 1.7 h evaluation, estimates) plus a budget search.
  `kl` scores the same 108 units exactly. Steps: `run A5 logprob_drop B2`, its test evaluations,
  then the same for `kl`. Needs E7 seed 0's scores committed (RC-G2 session 3).
- **A5 `kl` scores layers and KV groups only (2026-11-13; D07 and pre-registration section 7,
  no new decision):** the KL effect is scored exactly, and D07 section 1 scores channel groups by
  the first-order estimate, which has no KL form; so A5 `kl` runs on the exactly scored unit types
  (`pruning.units.types_by_variant` in `configs/experiments/ablations/A5.yaml`), its removal is
  exact, and it is reported as such. (RC-SMOKE at 9113632 refused it: "the first-order estimate
  does not support delta: kl".)

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- The pre-registration is frozen (`preregistration.frozen_on` set); the stage scripts refuse
  compression runs before that.
- RC-E2 done for the seeds you run, RC-B0 done and B2 set from it (D07 section 4).
- D07 section 1 answered (how a unit is switched off while scored) and
  `pruning.clinical.ablation_method` set.
- RC-E7 (or at least its B2 runs) done: the ablations are read against E7 at B2.
- `training.steps`, `training.data_subset` (and so the recovery length), `evaluation.max_new_tokens`,
  `inputs.image_longest_side` and `budgets.measurement.hardware` are set.
- The KL effect has no first-order estimate (its derivative is zero when the unit is present), so
  every unit of A5 must be scored exactly. If D07 section 1 chooses the first-order estimate for
  some unit type, the agent first changes A5 as D07 says (both variants on layers and KV groups
  only, both run, and `logprob_drop` then is no longer E7 and is run too) and updates this card.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and Kvasir-SEG, the private RC-D1 outputs, the teacher cache and the E2 adapters attached as
private datasets. Nothing from those goes into the repository.

Runtime: each run needs a scoring pass, a footprint search, a recovery training and two
evaluation passes. The agent fills in the estimate when it sets the card to `ready` (from the
RC-M1, RC-E2 and RC-E7 times); until then any number is a guess. Every run is independent: split
the runs over sessions and team members freely.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** card owner Amir; seed 0 on account 3 (Soheil) (docs/schedule.md section 7, 2026-11-08); no seeds 1 and 2.
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; E2 seed<k> adapter; teacher cache.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-A5"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-A5 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - run A5 kl B2 seed<k>
  - test evaluation A5 kl B2 seed<k>
- **Hand-offs it writes:** none (its results reach the others through git).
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
python scripts/run_card.py --card RC-A5 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-A5_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs score (04), remove and recover (05), evaluate (06) and benchmark (07)
and stops at the first stage that fails; a repeated command reuses existing scores when their
settings file matches. If a stage stops with "configuration incomplete", tell the agent through
the inbox instead of filling a setting in. Pruned models go to `checkpoints/` and per-probe
answers to `outputs/` (never committed): keep the `outcomes*.npz` files as a private dataset,
the paired comparisons of S11 need them.

## 4. What to commit back

For every run (`<run>` = `A5/<variant>`):

- `results/<run>/B2/seed<k>/metrics.csv`, `metrics_test.csv`, `efficiency.csv`,
  `efficiency_setup.json`, `removal.json` and `budget_search.csv`
- `results/<run>/nobudget/seed<k>/unit_scores.csv`, `unit_scores.settings.json` and
  `metrics.csv` (numbers per unit and the scoring settings, no images)
- This card with section 6 filled.

Check before committing: `git status` shows no images, adapters, checkpoints or
`outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Budget met | `budget_within_tolerance` in `metrics.csv` | 1 (a run outside the 3 % band is reported and marked, never hidden or re-tuned) |
| Weights really removed | `parameters_after` < `parameters_before` | always |
| Identical recovery | `recovery_fingerprint` in `removal.json` | the same as in every E5-E7 run |
| Protected layers kept | `removal.json` | no unit of a whole protected layer (first 2, last 1) |

## 6. Run report (filled by the person who ran it)

- Run by / date / seeds and variants run:
- Commit actually used:
- Hardware and library versions (`pip freeze | grep -E "torch|transformers|peft"`):
- Per run: wall time of scoring / search / recovery / evaluation, peak GPU memory:
- Names of the private datasets with the `outcomes*.npz` files:
- Anything unusual (errors, retries, changed settings):

**P8: A5 kl at B2, seed 0 (commit 10d5414; received 2026-12-05, committed unchanged, SHA-256
checked; no test number read).** All steps ok: run 215.4 min (scoring included: 5,333 s on 128
calibration images, the 108 exactly scored units, peak 8.28 GB), test 26.6 min, unfiltered test
42.4 min. 15 files: `results/A5/kl/nobudget/seed0/` (unit scores 108 rows, per-finding effects 324
rows, with their settings; `metrics.csv` 4 rows) and `results/A5/kl/B2/seed0/` (`metrics.csv` 119
rows; both test files 104 rows: fewer non-empty reliability bins, the same metric names
otherwise).

- **18 whole units:** 9 whole decoder layers (3, 4, 5, 7, 24, 28, 29, 32, 34) and 9 KV groups (one
  in each of layers 6, 8, 9, 20, 25, 26, 30, 31, 33); no channel group and nothing in a protected
  layer. A5 kl scores only the 108 exactly scored units (layers and KV groups; section 1,
  2026-11-13), so **it differs from E7 in its unit types as well as in its damage measure** (E7 B2
  removed 874 channel groups and 11 KV groups). The comparison on the same unit types is A5
  logprob_drop (the same 108 units, E7's exact scores).
- **Budget:** search footprint 6,132,129,952, inside the band. The benchmark peak 6,132,251,296 is
  34,120 bytes (+0.0006 %) above target x 1.03 (6,132,217,176): flagged with the dagger in every
  table that lists it (note of 2026-11-28; far below the 0.1 % rule).
- The shared recovery fingerprint a4c937ef3607ccad; level check -0.08 %; skipped updates 6 (for
  the scale alone, addendum to the note of 2026-11-26) and the five non-finite ones. Hand-off
  `A5_seed0_kl_outcomes` (dataset `a5-kl-b2-seed0`). Report
  `docs/runs/reports/run_report_RC-A5_seed0_kl.md`.

**P7: A5 logprob_drop at B2, seed 0 (commit a6741a3, account 3, 2026-12-05; received 2026-12-07,
committed unchanged, SHA-256 checked; no test number read).** All steps ok: run 123.4 min (E7 seed
0's exact scores of the 108 layers and KV groups taken, no scoring pass), test 26.7 min,
unfiltered test 42.5 min. 13 files: `results/A5/logprob_drop/nobudget/seed0/` (unit scores 108
rows, with their settings; `metrics.csv` 3 rows) and `results/A5/logprob_drop/B2/seed0/`
(`metrics.csv` 131 rows; test files 107 and 110 rows).

- **19 whole units:** 9 whole decoder layers (11, 12, 15, 17, 25, 29, 30, 33, 34) and 10 KV groups
  (one in each of layers 3, 5, 6, 7, 9, 10, 19, 27, 31, 32); nothing in a protected layer;
  parameters 3,754,622,976 to 3,013,731,328. The 9 layers are 9 of the 10 that A6 layers only
  (P9) removes (P9 also removes layer 9).
- **Budget:** inside the band (`budget_within_tolerance` 1). Benchmark peak 6,122,811,552, 9,405,624
  bytes under target x 1.03: no flag.
- The shared recovery fingerprint a4c937ef3607ccad; level check -0.08 %; skipped updates 22, 30,
  58, 106 and 117, all non-finite (no scale-only skip). Hand-off `A5_seed0_logprob_drop_outcomes`;
  the cell could not save the dataset (no Kaggle login), so `a5-logprob-b2-seed0` was saved by
  hand (research lead). The recovered model was not kept and no test answers were decoded in the
  session, so this arm has no decoded test answers (RC-EX1 section 3e) unless it is rerun
  (research lead, 2026-12-07). Report `docs/runs/reports/run_report_RC-A5_seed0_logprob_drop.md`.
