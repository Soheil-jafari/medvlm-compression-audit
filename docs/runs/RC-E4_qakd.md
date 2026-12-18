# Run card RC-E4: quantization-aware distillation (E4), seed 0

## 1. What and why

- **Seeds (seed plan, pre-registration section 11 item 12, Soheil and Amir, 2026-11-08):** seed 0 only, reported as exploratory / descriptive (no confirmatory test); the plan (`scripts/run_card.py`) refuses seeds 1 and 2. This replaces the seed counts written below.
- Stage: S08
- Experiments: E4, seeds 0, 1, 2 (3 runs). The student is trained from its pretrained weights
  with 4-bit weights already in the loop: learned step sizes per group of 128 weights, LoRA
  trained through the rounding, and GRACE's confidence-gated decoupled distillation on the
  cached top-20 teacher tokens (D08 option B). Same training pool, steps and optimiser as E2.
  The result is exported in the same 4-bit format as E3 `w4` and evaluated and timed the same
  way.
- Purpose: the "quantize during training" family of the audit.
- **2026-11-25:** the phase-B smoke passed at a304754 (`smoke_passed.yaml`); ready.
- **2026-11-24:** runs in sessions of about 6 h with a clean pause (`MEDCOMPRESS_STOP_AFTER_HOURS`;
  the card stops as "paused" and exports the resume hand-off `E4_seed0_resume`, which the next
  session attaches), after the phase-B smoke. Cells: `docs/runs/SESSIONS_2026-11-24_seed0_phase_b.md`.
- Status: `ready` for seed 0 (2026-11-11): every requirement of section 2 is met (frozen,
  RC-E0b done, the E2 training values set); its peak at 1 x 16 is not measured, so the
  out-of-memory rule of section 2 applies

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- **Memory (2026-10-17):** E4 now trains at micro-batch 1 x 16 **without** gradient
  checkpointing, like every training run (D06 amendment). It had checkpointing on for memory
  only, and its peak at 1 x 16 is not measured. Run seed 0 first. If it stops with "CUDA out of
  memory", stop there, keep the last 30 lines of the log and tell the agent: do not turn
  checkpointing back on yourself (the team decides).
- RC-Q0 passed; `quantization.kernel_class` and the library versions are set and pinned. **Met 2026-10-15:** RC-Q0 chose `TorchLinear`; gptqmodel 7.6.0 and bitsandbytes 0.50.2 are
  pinned.
- RC-E0b done (the teacher cache of the training pool on team storage; the manifest hash matches
  the logged one).
- `training.steps`, `training.data_subset` and `teacher_cache.pool_size` are set (the E2 values;
  E4 trains on exactly the E2 pool).
- The pre-registration is frozen before the first E4 run; `inputs.image_longest_side`,
  `evaluation.max_new_tokens` and `budgets.measurement.hardware` are set.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and the private RC-D1 outputs; the teacher cache attached as a private dataset.

Runtime per seed: **estimate** 1.5 to 3 times an E2 run of the same length (every step rounds
the weights, and the layers are recomputed in the backward pass to save memory). E2 seed 0's
training took 4.72 h (RC-E2 section 6, 27.2 s per update), so **about 7.1 to 14.1 h** of
training per seed (an estimate), plus the validation pass (about 0.5 h).

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** account 3 (lent by Farzan; Soheil starts it), seed 0, after RC-E9 (reassigned 2026-11-11; seed plan of 2026-11-08: seeds 1 and 2 are not run).
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; teacher cache.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-E4"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-E4 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - train E4 seed<k> (skipped when `E4_seed<k>_quantized` is attached)
  - validation E4 seed<k>
  - benchmark E4 seed<k>
  - test evaluation E4 seed<k>
  - unfiltered test evaluation E4 seed<k>
- **Hand-offs it writes** (each folder under `/kaggle/working/handoff/` becomes ONE private dataset, shared with the team only; manifest with SHA-256, commit, config hash, experiment, seed, budget): `E4_seed<k>_quantized`, `E4_seed<k>_outcomes`.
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
python scripts/run_card.py --card RC-E4 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-E4_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs the training (02), the evaluation (06) and the benchmark (07). The
codes go to `checkpoints/E4/nobudget/seed<k>/quantized/` (never committed); keep them as a
private dataset.

Keep `outputs/` (the per-probe `outcomes*.npz` files) as a private dataset too: the paired
comparisons (RC-C1) need the test-split ones. Write its name in section 6.

## 4. What to commit back

- `results/E4/nobudget/seed<k>/metrics.csv`, `metrics_test.csv`, `efficiency.csv`, `efficiency_setup.json`
- This card with section 6 filled.

Check before committing: `git status` shows no images, checkpoints, caches or `outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Trained as planned | `train_steps` in `metrics.csv` | equals `training.steps` |
| Every decoder matrix exported | `quantized_matrices` | 7 x the number of decoder layers |
| Real low-precision kernels | `low_precision_kernels_ok` in `efficiency.csv` | equals 1 |
| Training did not diverge | `train_loss_final` | finite (report the value) |

## 5b. RC-SMOKE out of memory (9113632) and the fix (2026-11-13)

The smoke's training stage ran out of memory (14.24 GiB on one T4) in `qakd.lsq_quantize`: for
every target layer autograd kept, until the backward pass, the float32 ratio `w / s` and the
16-bit quantized weight, about 6 bytes per decoder weight (2.78 billion of them, about 16.7 GB).
The settings stay (micro-batch 1 x 16, no gradient checkpointing). Fix in code only
(`qakd._qat_linear_function`): one autograd function per QAT layer that keeps the layer's input
(as the linear layer does anyway) and references to its LoRA matrices, step sizes and frozen
base; the quantized weight is built under `no_grad` in the forward and built again, with the
same operations, in the backward, layer by layer, and freed. Output and gradients are identical
bit for bit to the old code (test), and the graph keeps no weight-sized tensor per layer (test).
**Expected peak (estimate): about 13-14 GB of the T4's 15.6 GB** (E2's measured training peak
12.66 GB, plus about 0.35 GB of step sizes with their Adam state and gradients, plus at most
about 0.8 GB built and freed per layer for the largest MLP matrix). RC-E4 runs after RC-SMOKE
passed for it.

## 6. Run report (filled by the person who ran it)

**T1 (Soheil, 2026-12-05, commit a6741a3; received 2026-12-07).** Paused after update 113 of 625
on the session limit (stage 231.4 min, exit code 8, the expected pause); state saved and exported
as `E4_seed0_resume` (5 files, 0.62 GB), saved as `e4-seed0-s1` (6 files, names and sizes
checked). E4 starts from the pretrained checkpoint; the attached `e2-seed0-adapter` was ignored
(not read by RC-E4). Committed: `results/E4/nobudget/seed0/environment.json` and the report
`docs/runs/reports/run_report_RC-E4_seed0.md`. Loss 3.68, 2.03, 1.43, 1.21 at updates 25, 50,
75, 100. T2 runs the same cell unchanged (3.8 h) with `e4-seed0-s1` attached.

- **Skipped updates (2026-12-07; addendum to the note of 2026-11-26).** The log reads 9 skipped
  updates and 1 non-finite step at update 25, unchanged at 50, 75 and 100. The loop counts an
  update as skipped when the fp16 loss scale drops (`offline_kd.py`: the scaler's scale after the
  step is below the scale before) and as non-finite when the loss is not finite. So at least 8
  of the 9 were skipped for the loss scale alone, all within updates 1-25: the scaler starts at
  2^16 and halves on each overflow until it fits, the warm-up seen in the recoveries. The log and
  the results do not name the updates; `progress.json` in `E4_seed0_resume` lists them
  (`skipped_steps`, `nonfinite_steps`) and T2's hand-off carries the same lists on. No rule
  limits skipped updates (RC-E4's pass criteria: `train_steps` equal to `training.steps`, every
  matrix exported, kernels ok, final loss finite). The update numbers are to be read from
  `progress.json` of `e4-seed0-s2` after T2 (Soheil prints it; research lead, 2026-12-07) and
  added here and to the addendum.
- **Pace (2026-12-07).** About 2 min per update (113 updates in 231.4 min including setup), about
  4.4 times E2's 27.2 s. The estimate above (1.5 to 3 times E2) was written before the memory fix
  of 2026-11-13, which builds each layer's 4-bit weight under `no_grad` in the forward pass and
  builds it again in the backward pass: 196 matrices, twice, in each of the 16 micro-batches of an
  update. Nothing in the log points to a fault. The second T4 is unused by design (the card runs
  on one GPU; using both would need new code). **Corrected estimate:** 625 updates at about 2 min,
  about 20.7 h of training; after T1, 512 updates (about 17 h) plus about 2 h for the export, the
  validation pass, the benchmark and the two tests, so about 19 GPU h, at 3.8 h per session about
  5 more training sessions (T2-T6) and the final one.
- **Saving and a longer stop (2026-12-07).** The training state (adapter, optimizer, scaler, random
  states, data position) is saved every 50 updates and when the run pauses, and the resume is
  exact; `MEDCOMPRESS_STOP_AFTER_HOURS` is not part of the recipe's fingerprint, so a longer stop
  changes nothing in the recipe. A crash loses at most 49 updates of the saved state, but
  `run_card` exports the resume hand-off and saves the dataset only when the run pauses or
  finishes: after a crash or a session timeout nothing is exported, so the whole session is lost
  unless its `/kaggle/working` survives (not checked here). About 9.5 h for a middle session
  leaves room for setup, the last update, the export and the upload within Kaggle's 12 h.
- **Stop changed from T3 on (research lead, 2026-12-07).** T2 runs with
  `MEDCOMPRESS_STOP_AFTER_HOURS=3.8` (unchanged); from T3 on `MEDCOMPRESS_STOP_AFTER_HOURS=9.5`.
  The recipe is unchanged (the stop is not in the fingerprint). T3 attaches `e4-seed0-s2` and
  saves `e4-seed0-s3` (to about update 512); the final session attaches `e4-seed0-s3`, saves
  `e4-seed0-s4` and runs the export, validation, benchmark and tests. Soheil's order: PS2
  alongside T2, then the FBR follow-up's smoke F0, then T3. The skipped-update numbers: Soheil
  prints `progress.json` from `e4-seed0-s2` after T2; the addendum is filled in then.
- **T2 failed before training (Soheil, 2026-12-08, at b3947b1).** Inputs D, C and only
  `e4-seed0-s1`. Stage 02 stopped at once (exit code 5, about 13 min of setup, no update):
  `[inputs] check failed: .../checkpoints/E4/nobudget/seed0/resume already exists here`. Cause (a
  bug, since 2026-10-16): `run_card.py` attaches every hand-off before step 1, and a `resume`
  hand-off is copied, not linked, because training writes into it; each step then attached the
  same hand-off again with `--from`, found the copy, and refused it (a linked hand-off passes,
  being the same link). T1 started without a resume hand-off, so no card had resumed from an
  attached one before. The `E4_seed0_resume` listed in T2's report is the untouched copy of
  `e4-seed0-s1`'s state, exported again after the failure; a failed card saves no dataset, and
  `e4-seed0-s1` is intact. **Fixed 2026-12-08** (`bundles.attach_handoff`): the card copies the
  state once; the steps it starts verify and check the hand-off again but do not copy it, so
  training starts from the copy, and the tests after a finished training do not bring back the
  state training removed. Anything already at the resume path when the card attaches (a foreign
  folder, or an earlier session's state) still stops the card (exit code 5). Tests:
  `tests/test_resume_attach.py`.
- **T2 reruns as the long session (research lead, 2026-12-08).** T2 now runs with
  `MEDCOMPRESS_STOP_AFTER_HOURS=9.5`, attaches only `e4-seed0-s1` and saves `e4-seed0-s2`; the
  failed attempt had no training in it, so the plan is T2 long, then a final session (attaches
  `e4-seed0-s2`, saves `e4-seed0-s3`, the same 9.5). By estimate (about 2 min per update) T2
  reaches about update 390; the final session then trains the remaining about 235 updates
  (about 7.8 h, under the 9.5 h stop, which counts training time only) and runs the export,
  validation, benchmark and tests (about 2 h), about 10 h with setup. If T2 ends earlier, the
  final session pauses at 9.5 h and one more session (attach `e4-seed0-s3`, save
  `e4-seed0-s4`) finishes. This replaces "T2 3.8 h, T3 9.5 h" above. The skipped-update numbers
  come from `progress.json` of `e4-seed0-s2`, as before.
- **T2 ran (Soheil, 2026-12-09, at e4d9b3d): the first real resume worked.** Inputs D, C and
  `e4-seed0-s1`; `[inputs] E4 seed 0 resume verified; the card copied it`, then `resuming from step
  113 of 625`; paused after update 396 (572.5 min, exit code 8, the planned pause); hand-off
  `E4_seed0_resume` (5 files, 0.62 GB), `DATASET OK soheiljafarifard/e4-seed0-s2` (not shared).
  Loss 1.25, 0.92, 0.86, 0.89, 0.83, 0.78, 0.78, 0.83, 0.73, 0.69, 0.67 at updates 125-375. About
  2.0 min per update (283 updates in 9.5 h of training). No results files (the run is not
  finished); the report is committed as `docs/runs/reports/run_report_RC-E4_seed0_s2.md` (T1's
  is `run_report_RC-E4_seed0_s1.md` since 2026-12-17, the last session's `run_report_RC-E4_seed0.md`). The final session (`e4-seed0-s3`) is running: 229 updates,
  about 7.6 h of training, under the 9.5 h stop, then the export, validation, benchmark and tests.
- **Skipped updates after T2 (2026-12-09; for the addendum).** The log reads, at updates 125, 150,
  300 and 375: non-finite steps 1, 2, 3, 3 and skipped updates 9, 10, 11, 11. The counts rise
  together, by 2 each, between updates 126-150 and 276-300: the 2 updates skipped in T2 were both
  non-finite, and none was skipped for the loss scale alone after T1's first 25 updates. The
  update numbers still come from `progress.json` (`skipped_steps`, `nonfinite_steps`), now in
  `e4-seed0-s2`, not yet printed.
- **The final session trained, then failed (reported 2026-12-14; recorded 2026-12-17).** 625 of
  625 updates, the model saved, then `06_evaluate.py` stopped at `import gptqmodel`: `cannot
  import name 'Tokenicer' from 'tokenicer'`. GPTQModel 7.6.0 asks for `tokenicer>=0.0.14` with no
  upper limit, and the class it imports is gone from 0.0.31 on (2026-12-11). Reproduced here with
  a fresh install of `requirements/*.txt` (it takes 0.1.14). Fixed: `tokenicer==0.0.23` in
  `requirements/train.txt`; a fresh install with the pin imports (Windows, Python 3.11; Kaggle has
  not run it yet). Every quantization card now tries that import before its first step, so a
  broken install costs minutes, not a training.
- **Evaluation only (2026-12-17).** With `E4_seed0_quantized` attached the card skips the
  training (the teacher cache is then not needed) and runs the validation, the benchmark and
  both tests. Cell: section 7.
- **The training rows** (`train_steps`, `train_loss_final`, `quantized_matrices` and the others)
  are only in the failed session's `results_to_commit`: that zip is committed **before** the
  evaluation-only session clones the repository, which then adds its rows to the same
  `metrics.csv`. Without it the card prints a note, and section 5's first, second and fourth
  checks cannot be read.
- **The 24 skipped updates against the rules.** No rule limits skipped updates (section 5; the
  addendum of 2026-12-07 to the note of 2026-11-26), and the scale-only retry belongs to the FBR
  study, not to this loop. By the logged counts: 16 updates had a non-finite loss and 8 were
  skipped for the loss scale alone, all 8 in updates 1-25. From update 376 on, 13 more were
  skipped and all 13 were non-finite. **E2 seed 0 has the same count, 16 non-finite of 625, on the
  same pool, order and seed** (12 of them after update 400), where the training images with a
  non-finite fp16 vision output are the known cause (RC-CAL0: 24 of 4,513); section 8 checks that
  E4's are the same updates. Open point for the research lead: each skip halves the loss scale and
  it doubles only after 2,000 clean updates, so 24 skips end at 65,536 x 0.5^24 = 0.004 (E2 seed 0:
  1.0, after 16). Small fp16 gradients can underflow at that scale; whether the last updates were
  affected is not known from the counts. Derived, not measured. **Research lead, 2026-12-18:** the
  removed row is accepted, as for E1; the underflow analysis goes into the paper's limitations, as
  "derived from the counts, not measured"; the section-8 printout is read when it comes.
- **The update numbers.** `progress.json` of `e4-seed0-s2` lists those up to update 396. The final
  session's state was removed when its model was saved, as the code does, so the numbers after 396
  were never written to a file; the log gives counts every 25 updates. Section 8 prints the first
  and rebuilds the rest. From now on the stage writes `training_steps.json` beside `metrics.csv`.
- **The failed session's zip is committed (received 2026-12-17; SHA-256
  `db538c7dcf6129d031a51fc1e5fdba796e05ddd77b03bc5ead0cf3154d1e253f`; 3 files, unchanged):**
  `results/E4/nobudget/seed0/metrics.csv` (10 rows), `environment.json` and the run report. Training
  rows: `train_steps` 625, `train_examples_seen` 10,000, `quantized_matrices` 252 (7 x 36), 24 skipped and 16 non-finite updates, 75,822 s over the sessions, peak 12,765,958,656
  bytes.
- **One row removed, in its own commit, as for E1 seed 0 (RC-E1, section 6).** `train_loss_final` had no
  finite value (it is the mean of the last 10 updates, and at least one was non-finite), which the
  results schema does not accept: the aggregation stopped on it. Nine rows are left. The stage now
  writes `train_loss_final_finite` (as E1 and E2 do), leaves a non-finite row out, and keeps every
  update's loss in `training_steps.json`.
- **Section 5's fourth check, for the research lead.** Read to the letter ("`train_loss_final`
  finite") it is not met, for the same reason as E1's and E2's seed 0. The finite mean of the last 10
  updates was not recorded and cannot be recovered. The logged losses of updates 400 to 625 (every 25)
  are all finite: 0.6989, 0.5624, 0.6390, 0.6032, 0.7591, 0.5031, 0.5735, 0.4623, 0.5635, 0.5710. The
  first two checks are met; the third waits for the benchmark.
- **What is fp16 in the backward pass (from the code, 2026-12-17; types traced with a small CPU run of
  the layer).**

  | Tensor | Type |
  |---|---|
  | Base weights (frozen) | fp16 in memory; converted to fp32 inside the quantizer |
  | The quantized weight in the matrix product | fp16 |
  | Activations, and **their gradients** (`grad_out`, `grad_x`) | fp16 |
  | **The gradient of each quantized weight** (`grad_w` = `grad_out`' x activations) | computed and stored in fp16 |
  | LoRA A and B, the LSQ step sizes, and their gradients | fp32 |
  | The merged weight and the quantizer's arithmetic in the backward pass | fp32 |
  | The distillation loss, accumulation, unscaling, clipping, AdamW | fp32 |

  Every LoRA and step-size gradient is computed from `grad_w`, so what fp16 has already rounded to
  zero there is gone before fp32 starts. **In plain words: yes, a scale of 0.004 can turn small
  gradients into zeros, and those gradients feed everything that is trained.** The value stored is
  the true one x scale / 16 (16 micro-batches), and fp16 rounds anything below about 3e-8 to zero:

  | Loss scale | In updates (from the logged counts) | True gradient elements below this become 0 |
  |---|---|---|
  | 128 | 25 to 125 | 4e-9 |
  | 16 | about 400 | 3e-8 |
  | 4 | 425 to 525 | 1.2e-7 |
  | 0.5 | 550 | 9.5e-7 |
  | 0.25 | 575 | 1.9e-6 |
  | 0.016 | 600 | 3.1e-5 |
  | 0.004 | 625 | 1.2e-4 |

  Large elements survive, and each LoRA gradient is a sum over many elements, so an update is
  weakened or distorted rather than lost. E2 seed 0 ended at a scale of 1. So E4 is more exposed than
  E2 in about its last 75 updates of 625, strongly in the last 25 to 50. **Derived, not measured:**
  how many elements were lost depends on the gradients' sizes, which no log holds. Nothing in E4
  changes; the paper reports it as a limitation (research lead, 2026-12-17).
- **Evaluated (account 3, 2026-12-17 22:52, section 7, at `97499b4`; committed 2026-12-18).**
  Training skipped; validation 40.0 min, benchmark 10.9, test 39.2, unfiltered test 59.6, all ok;
  `- Outcome: all steps ok`; `tokenicer 0.0.23` imported. The zip `results_RC-E4_seed0.zip`
  (SHA-256 `69e1dee9791a9b4467bb0f90c31a9c5fe1b7bfcf4779266c048359534fb7db52`) is committed
  unchanged, 6 results files and the report:

  | File | SHA-256 | Rows |
  |---|---|---|
  | `results/E4/nobudget/seed0/metrics.csv` | `3222a12f22daa757f8f966b1da44d465137ae3f549639ddce8d93e4c9fec91b2` | 123 (the 9 training rows, unchanged, and 114 validation rows) |
  | `results/E4/nobudget/seed0/metrics_test.csv` | `7c1a6ad3a5221db6e822b87e5a62f40c3759c313fddbd01f09af8e8591944c1c` | 119 |
  | `results/E4/nobudget/seed0/metrics_test_unfiltered.csv` | `18dfba00f1563fe7ce9b87236055f8e463cc96e005ece21a9330525884c9cbf9` | 119 |
  | `results/E4/nobudget/seed0/efficiency.csv` | `6353e7c40cc7d8e8b6871fc0c621dd25a5e6b7b9429c09186d01fc32c65e85ea` | 14 |
  | `results/E4/nobudget/seed0/efficiency_setup.json` | `424b85b8b89682ff6f5ba8d042d830b772cf61c79da926d112a5d4da3e3cbf5d` | - |
  | `results/E4/nobudget/seed0/environment.json` | `9f0a5b983f716694867b77346e1efba77d3209bed76ed0b2bee634755a1531fb` | - |
  | `docs/runs/reports/run_report_RC-E4_seed0.md` | `63f83e7cce43d416c1985e5a9f13a2e7e69b6823f7e4bbce9d1bb3a4e2e434e1` | - |

  Only `lesion_mask_margin_effect` is left out of the rows, as for every 3B arm. Benchmark peak
  3,517,358,496 bytes; `low_precision_kernels_ok` 1, so section 5's third check is met (the first
  two were met; the fourth is the open point above). Outcomes: **`alexbd79/e4-seed0-outcomes`**
  (`DATASET OK`, 4 files; shared with soheiljafarifard and stamir), read by RC-C1 and RC-EX1. PS3
  (decoded tests) follows on account 3 (completion page, section 3).

- Run by / date / seeds:
- Commit actually used:
- Hardware and library versions:
- Wall time and `train_peak_gpu_bytes`:
- Teacher cache manifest hash:
- Pass criteria: all met / not met (list):
- Anything unusual:
- Names of the private datasets with the checkpoints and `outcomes*.npz` files:

## 7. Evaluation only, from the trained model (2026-12-17)

Soheil, GPU T4, Internet on, Secrets attached. Inputs: `medcompress-data` and
`e4-seed0-quantized` only. The dataset must hold the hand-off folder `E4_seed0_quantized` with its
`bundle_manifest.json` (the failed session wrote it under `/kaggle/working/handoff/`). The failed
session's zip is committed (section 6). About 2.5 h by estimate (validation and benchmark about
0.8 h, the two tests about 1.4 h as E8 at B1, setup). Saves `e4-seed0-outcomes`.

**How `e4-seed0-quantized` is made (Soheil; CPU; Internet on; Secrets on; before that notebook gets a
newer version).** Input: the notebook of E4's failed final session (Add Input, Your Work, Notebooks),
and nothing else. `/kaggle/temp` holds two copies of the model (its size was not recorded; E3
`awq_w4`'s hand-off is 3.41 GB; the cell prints the size and the free space).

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
pip install -q "kaggle==2.2.5" six
Q=$(find /kaggle/input -path "*handoff/E4_seed0_quantized/bundle_manifest.json")
[ "$(echo "$Q" | grep -c .)" = 1 ] || { echo "STOP: expected one handoff/E4_seed0_quantized, found: ${Q:-none}"; exit 1; }
Q=$(dirname "$Q"); du -sh "$Q"; df -h /kaggle/temp | tail -1
python scripts/handoff.py verify "$Q" --kind quantized || exit 1
SAVE=/kaggle/temp/e4_quantized; rm -rf "$SAVE"; mkdir -p "$SAVE" && cp -r "$Q" "$SAVE/E4_seed0_quantized"   # alone: not the resume state beside it
python scripts/handoff.py verify "$SAVE/E4_seed0_quantized" --kind quantized || exit 1
MEDCOMPRESS_SHARE_WITH=stamir,alexbd79 python scripts/save_dataset.py --name e4-seed0-quantized --src "$SAVE"
```

Send back the two `OK` lines and the `DATASET` and `SHARE` lines.

**The layout section 7 needs: this one, no other.** `find_inputs.py handoff E4_seed0_quantized` takes the
folder of the one `bundle_manifest.json` whose path contains that name (case, `-` and `_` do not
matter), at any depth, so the dataset's `E4_seed0_quantized/` folder is found, and so would be a
dataset with a `handoff/` folder above it. It stops if two attached folders match: attach the dataset
**or** the notebook's output, not both.

**The evaluation.**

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
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1
Q=$(python scripts/find_inputs.py handoff E4_seed0_quantized) || exit 1   # without it the card would train
python scripts/handoff.py verify "$Q" || exit 1
grep -q "train_steps" results/E4/nobudget/seed0/metrics.csv 2>/dev/null \
  || echo "NOTE: the training rows are not committed yet (section 6)"
python scripts/run_card.py --card RC-E4 --seed 0 --from "$Q" --save-dataset e4-seed0-outcomes \
  > /kaggle/working/card_full.txt 2>&1; CODE=$?
grep -E "^== |^- Outcome|^- Saved as a dataset|^environment check|^input check|does not import|NOTE:|DATASET" /kaggle/working/card_full.txt
echo "run_card exit code: $CODE"; ls -l /kaggle/working/results_*.zip
```

Send the zip and the printed lines, not `card_full.txt` (it holds test numbers). Then PS3 runs with
`medcompress-data`, `e2-seed0-adapter` and `e4-seed0-quantized` (completion page, section 3).

## 8. The skipped updates' numbers (CPU, a few minutes; prints numbers only)

Inputs: `medcompress-data`, `e4-seed0-s2`, the dataset with RC-CAL0's `vision_scan_student.csv`
(for example `rc-cal0-scan`) and, if it can be attached, the final session's notebook output (for
its log). Internet on.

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
P=$(find /kaggle/input -path "*E4_seed0_resume*" -name progress.json | head -1)
[ -n "$P" ] || { echo "STOP: e4-seed0-s2 is not attached"; exit 1; }
python - "$P" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
skipped, bad = p["skipped_steps"], p["nonfinite_steps"]
print("saved at update", p["step"])
print("skipped updates:", skipped)
print("non-finite updates:", bad)
print("skipped for the loss scale alone:", sorted(set(skipped) - set(bad)))
PY
DATA=$(python scripts/find_inputs.py data) || exit 1
SCAN=$(find /kaggle/input -name vision_scan_student.csv | head -1)
[ -n "$SCAN" ] || { echo "STOP: vision_scan_student.csv is not attached"; exit 1; }
echo "updates whose 16 examples hold an image with a non-finite vision output:"
python scripts/check_nonfinite_steps.py --exp E4 --seed 0 --section training --data-root "$DATA" \
  --scan "$SCAN" | grep -vE "^  step"                            # the sample ids stay out of the output
echo "the final session's log, if attached:"
find /kaggle/input -name "*.txt" -path "*" -exec grep -hE "^step (4|5|6)[0-9][0-9]/625" {} + | sort -u | sort -t' ' -k2 -n
```

**How it is read:** the non-finite updates of `progress.json` are in the rebuilt list, the rebuilt
list has 3 updates up to 375 and 16 up to 625, and its counts every 25 updates equal the log's.
Then the 16 non-finite updates are those images and the list gives their numbers. Any difference
goes to the research lead.
