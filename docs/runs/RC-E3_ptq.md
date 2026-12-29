# Run card RC-E3: post-training quantization of E2 (w4, w8, w8a8): seed 0, and w8 at seeds 1 and 2 (H2)

## 1. What and why

- **Seeds (seed plan, pre-registration section 11 items 12 and 14, Soheil and Amir, 2026-11-08):** `w8` joins the 3-seed tier so that **H2 stays confirmatory**: seeds 0, 1, 2 (each E2 seed quantized deterministically; about 5.4 GPU h for seeds 1 and 2), and seeds 1 and 2 run under the futility rule (the plan refuses them before `results/seed_plan/comparator_B2.json` is committed, or when it says stop; a seed 1 or 2 session runs `w8` only). `w4` and `w8a8`: seed 0 only, exploratory. This replaces the seed counts written below.
- **Seeds 1 and 2 of `w8` and `w4` (amendment of 2026-12-27, part B; made after the results were seen, post hoc and
  exploratory):** the only seeds allowed after the futility stop, one variant per session (`--seed 1 --variant w8`), with seed 0's
  settings and seed 0's calibration set. They run on account 3 by `SESSIONS_2026-12-27_post_hoc.md`, section 3. Soheil and
  Amir confirmed the exception on 2026-12-27; their files are in `results/exploratory/post_hoc/`, never in `results/E3/`. H2 does not read them. Done (notebook Q): 4 of 4, committed unchanged on 2026-12-29.
- Stage: S08
- Experiments: E3, variants `w4` and `w8` (GPTQ, groups of 128, GPTQModel kernel) and `w8a8`
  (LLM.int8), one run per E2 seed (0, 1, 2): 9 runs. Each run is evaluated on the
  **validation** split now and on the **test** split after the pre-registration freeze, and
  timed with the budget protocol.
- Purpose: the "quantize after training" family of the audit (D08).
- Status: `ready` for seed 0 (2026-11-14): every requirement is met. The fp16 calibration check
  of seed 0 is committed (RC-CAL0 part B: the student checked on 256 images, 4 replaced;
  `results/calibration/seed0_replaced.csv`), RC-SMOKE passed for RC-E3 at a237c5c (with the
  cleaned calibration set and the layer-0 GPTQ checks), and the test drop list is committed
  (`results/data/nonfinite_drop.csv`, 9f04c4f) for its test evaluations. Seed 0 runs again in full
  (attempt 1 stopped on a NaN Hessian, section 5c). Seeds 1 and 2 (`w8` only) stay behind the
  futility gate (seed plan).

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- RC-Q0 passed; `quantization.kernel_class` and `quantization.library_versions` are set and
  the versions are pinned in `requirements/train.txt`. **Met 2026-10-15:** RC-Q0 chose `TorchLinear`; gptqmodel 7.6.0 and bitsandbytes 0.50.2 are
  pinned.
- RC-E2 done for the seed you run (the E2 adapter on team storage).
- RC-D1 done (the calibration images are 128 training images, drawn with the run seed, the
  same ones the pruning criteria use).
- The pre-registration is frozen before the first E3 run (compression runs come after the
  freeze); `inputs.image_longest_side`, `evaluation.max_new_tokens` and
  `budgets.measurement.hardware` are set.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and the private RC-D1 outputs; the E2 adapter attached as a private dataset. Nothing from those
goes into the repository.

Runtime per run: **estimate** under an hour for GPTQ on 128 calibration images (RC-Q0 reports
the speed on 16 images), plus the evaluation and timing; LLM.int8 needs no calibration. Each
run is independent; one session per seed is fine.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** Amir, seed 0 (reassigned 2026-11-11); `w8` seed 1 on account 3 (Soheil), seed 2 Amir (docs/schedule.md section 7).
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; E2 seed<k> adapter.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-E3"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-E3 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - run E3 w4 seed<k>
  - test evaluation E3 w4 seed<k>
  - run E3 w8 seed<k>
  - test evaluation E3 w8 seed<k>
  - run E3 w8a8 seed<k>
  - test evaluation E3 w8a8 seed<k>
- **Hand-offs it writes** (each folder under `/kaggle/working/handoff/` becomes ONE private dataset, shared with the team only; manifest with SHA-256, commit, config hash, experiment, seed, budget): `E3_seed<k>_quantized`, `E3_seed<k>_outcomes`.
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
python scripts/run_card.py --card RC-E3 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-E3_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs quantize (03), evaluate (06) and benchmark (07) in order and stops at
the first stage that fails. If a stage stops with "configuration incomplete", a setting above
is still open: do not fill it in yourself, tell the agent through the inbox. The quantized
codes go to `checkpoints/E3/<variant>/nobudget/seed<k>/quantized/` (never committed); keep them
as a private dataset.

Keep `outputs/` (the per-probe `outcomes*.npz` files) as a private dataset too: the paired
comparisons (RC-C1) need the test-split ones. Write its name in section 6.

**Benchmark only, seed 0 (2026-11-15): re-measure `efficiency.csv` from the saved hand-off.**
Account 3 (where `e3-seed0-handoff` is), Kaggle T4 x2 (the card uses one T4), Internet on. Attach
`medcompress-data`, `e2-seed0-adapter` (the parent is rebuilt from it) and `e3-seed0-handoff`.
Nothing is quantized or evaluated again; the three `efficiency.csv` files are replaced (a dated
re-measurement: record old and new in section 6). Estimate: about 40 min (three loads of E2 plus
the swap, and three timing sweeps of about 8-12 min each).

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
python scripts/run_card.py --card RC-E3 --seed 0 --only benchmark 2>&1 | tee /kaggle/working/run_card_RC-E3_benchmark.txt
echo "exit code: ${PIPESTATUS[0]}"
```

Expected (estimate): `w4` peak near RC-Q0's 3.8 GB, `w8` near 5.2 GB, every peak minus
`state_bytes` well under 1 GB at batch 1; `benchmark_excluded_bytes` near 0 (the replaced fp16
weights are now freed during the swap); `num_parameters` 3,754,622,976 for all three (the logical
count).

## 3b. E3 `awq_w4`: AWQ, exploratory (amendment of 2026-11-20)

AWQ (Lin et al., MLSys 2024) on E2, 4-bit weights in groups of 128, the same 128 cleaned
calibration images (each with its question and ground-truth answer) and the same decoder targets
as `w4`, seed 0; then the same validation, tests and benchmark. Library: GPTQModel 7.6.0, already
pinned (`METHOD.AWQ`); kernel `AwqTorchLinear` (pure PyTorch, runs on a T4; AWQ Marlin needs
compute capability 8.0), the AWQ counterpart of `w4`'s `TorchLinear`. Checked end to end on CPU
on a small Qwen2.5-VL (`tests/test_awq.py`): our calibration inputs, AWQ, the save, the reload with
`AwqTorchLinear`, yes/no scoring; not yet run on a GPU. The grid is symmetric (no zero points),
as `w4`'s GPTQ grid; `o_proj` gets no AWQ scale under grouped-query attention and is rounded on
the same grid (the manifest records both). Without `--variant` the card runs the
three pre-registered variants only; `awq_w4` has its own hand-offs (`E3_seed0_awq_w4_quantized`,
`E3_seed0_awq_w4_outcomes`). Stage 03 saves the merged E2 to a temporary folder (about 7.5 GB) for
GPTQModel and removes it afterwards; the AWQ checkpoint is about 3.5 GB (estimates).

(a) Smoke and scale check (any account, T4 x2; attach `medcompress-data`, `e2-seed0-adapter`).
The smoke runs stages 03, 06 and 07 with 2 calibration images (after the fp16 calibration check
it reads); the scale check runs AWQ at full size on the first 4 decoder layers with the real 128
calibration examples, reloads the result with `AwqTorchLinear` and prints the seconds per layer,
the peak and an estimate for all 36 layers. About 1-1.2 h in all (an estimate). Send
`/kaggle/working/smoke/smoke_report.md`, `/kaggle/working/scale/scale_report.md` and the last 40
lines of both logs.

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
python scripts/smoke_cards.py --job "E3 awq_w4" 2>&1 | tee /kaggle/working/smoke_awq.txt
echo "smoke exit code: ${PIPESTATUS[0]}"
python scripts/scale_check.py --check awq 2>&1 | tee /kaggle/working/scale_awq.txt
echo "scale check exit code: ${PIPESTATUS[0]}"
```

(b) The run, once (a) passes (any account, T4 x2; attach `medcompress-data`, `e2-seed0-adapter`).
About 2.5-3.5 h (an estimate: AWQ about the scale check's per-layer time x 36; validation 0.5 h,
test 0.5 h, unfiltered test 0.8 h and the benchmark 0.15 h, `w4`'s measured times). Save the two
hand-off folders as private datasets; send `results_to_commit/` and the run report.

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
python scripts/run_card.py --card RC-E3 --seed 0 --variant awq_w4 2>&1 | tee /kaggle/working/run_card_RC-E3_awq_w4.txt
echo "exit code: ${PIPESTATUS[0]}"
```

## 4. What to commit back

For each variant `<v>` and seed `<k>`:

- `results/E3/<v>/nobudget/seed<k>/metrics.csv`, `metrics_test.csv` and `efficiency.csv`
- `results/E3/<v>/nobudget/seed<k>/efficiency_setup.json` (hardware, protocol, kernel classes)
- This card with section 6 filled.

Check before committing: `git status` shows no images, checkpoints, caches or `outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Real low-precision kernels | `low_precision_kernels_ok` in `efficiency.csv` | equals 1 for every run; a run with 0 is not reported as quantized |
| Calibration as planned | `quantization_calibration_images` in `metrics.csv` (w4, w8) | equals 128 |
| Every decoder matrix quantized | `quantized_matrices` (w4, w8) | 7 x the number of decoder layers |

## 5b. Seed 0 run at commit 262a4f1: the offload check (2026-11-13)

At that commit `run_experiment.py` ran each variant's stages (quantize, validation evaluation,
benchmark) in one process, and the evaluation and benchmark loaded the model with
`device_map="auto"`. If the quantize stage's student was still on GPU 0, the next load was
split onto the CPU (as in RC-G2 session 1). Then either the load crashed in the adapter check
("Tensor.item() cannot be called on meta tensors"), or, when only modules without LoRA weights
were moved (e.g. `lm_head`), it ran on silently, slower and with wrong memory. The test and
unfiltered test evaluations are separate steps (their own process) and are not affected.

**Check** (in the session's output): `grep -n -i -E "offload|meta device|meta tensors"
/kaggle/working/run_card_RC-E3*.txt /kaggle/working/logs/RC-E3_seed0.log`.
- No match: the evaluation and benchmark were on the GPU; keep the results.
- Any match: the validation metrics and `efficiency.csv` of that variant are invalid; run
  `--card RC-E3 --seed 0` again on the fix commit. A second check: each variant's
  `peak_memory_bytes` should be near RC-Q0's (w4 3,797,138,944; w8 5,197,114,880; w8a8
  5,073,484,288 bytes, synthetic images) and `warm_latency_s` not far above E2's 0.987 s; an
  offloaded run shows a much lower peak and a much higher latency.

## 5c. Seed 0 at 427c3ce: NaN Hessian at layer 0 (2026-11-13)

Stage 03 stopped 2 min in: "GPTQ layer 0 q_proj, k_proj, v_proj: Hessian has 4194304
non-finite entries; input min=nan, max=nan". **What the message does and does not show:** the
min and max are running bounds over all 128 calibration examples, and 4,194,304 = 2,048 x
2,048 is every entry of that Hessian; a single token with non-finite values in a single example
makes every entry NaN (each entry sums over all tokens). So it shows that at least one of the
128 examples gave a non-finite layer-0 input, not that every input was NaN. The earlier
diagnostic looked at examples 1-4 only, which were finite through the same capture code. The
likely source is one training image on which the fp16 student overflows (E2's training skipped
16 of 625 updates because a micro-batch's loss was not finite, section 6 of RC-E2); which step
overflows is not known yet. The capture itself was checked on the tiny model: what it records
equals, bit for bit, what the model's own full forward feeds layer 0 and every target.

**Next (Amir, one T4, `medcompress-data` and `e2-seed0-adapter` attached), after the clone and
install lines of section 3:**

```bash
export CUDA_VISIBLE_DEVICES=0
python scripts/check_gptq_inputs.py --exp E3 --variant w4 --seed 0 --layers 0 --gptq \
  2>&1 | tee /kaggle/working/check_gptq_inputs.txt
```

It runs stage 03's own capture over all 128 calibration batches, prints every batch's
finiteness and absmax at each step (pixel values, vision tower output, inputs_embeds,
position ids, layer-0 input, each captured input), compares the first batch and the first
non-finite batch with the model's own forward, and names the non-finite examples (sample ids;
stage 03's error now names them too). Send the output. What to do with such an example (leave
it out, run the vision tower in float32 for calibration, or something else) is a team decision:
it changes the calibration set or the numerics, so nothing is changed before it. RC-E3 runs
again only after that decision and after RC-SMOKE passed for RC-E3.

## 6. Run report (filled by the person who ran it)

Seed 0 at `d2322fa` failed about 2.2 minutes into `w4` at the first Cholesky factorization
(leading minor 1). That commit already cast activations to FP32, so the traceback alone
cannot establish FP16 overflow. Rerun seed 0 in full after the Hessian validation fix.
For a read-only diagnostic, use the setup in section 3 and replace the runner command and
final echo with:

```bash
DATA=$(python scripts/find_inputs.py data)
ADAPTER=$(python scripts/find_inputs.py handoff E2_seed0_adapter)
CUDA_VISIBLE_DEVICES=0 python scripts/check_gptq_inputs.py --exp E3 --seed 0 \
  --variant w4 --layers 0-2 --data-root "$DATA" --from "$ADAPTER"
```

The diagnostic prints per-batch statistics for each linear on the unquantized E2 parent.
A finite FP32 Hessian and a non-finite FP16 Hessian demonstrate overflow in the diagnostic's
FP16 path for that batch. The full rerun checks the actual accumulated Hessians. If finite
Hessians require damping retries, report the retry count and maximum effective damping
from the metrics, and the per-matrix entries from the checkpoint manifest.

**Seed 0, reported by Soheil on 2026-11-15 (account 3, commit 14f69c9): all steps ok, about 8 h
in all** (`w4`, `w8`, `w8a8`: quantization, validation, benchmark, test and unfiltered test).

- Files committed unchanged (SHA-256 of each checked against the attached `results_to_commit/`):
  `results/E3/<w4|w8|w8a8>/nobudget/seed0/` `metrics.csv`, `metrics_test.csv`,
  `metrics_test_unfiltered.csv`, `efficiency.csv`, `efficiency_setup.json`, `environment.json`
  (18 files).
- GPTQ: 0 damping retries for `w4` and `w8` (2,127 s and 2,140 s); 128 calibration images (the
  cleaned set of seed 0).
- Validation, op macro balanced accuracy: `w4` 0.808, `w8` 0.838, `w8a8` 0.850 (E2 seed 0: 0.836);
  oesophagitis op sensitivity `w4` 0.757 (E2 0.892). The quantized weights ran: `w4` differs
  clearly from E2.
- Benchmark as committed: peak memory `w4` 9,075,524,096, `w8` 10,473,628,160, `w8a8`
  10,397,130,240 bytes. **These peaks are wrong** (2026-11-15): peak minus `state_bytes` is the
  same 5.67 GB for all three, about E2's fp16 decoder, so the replaced fp16 weights were still
  allocated when the peak counter was reset before the benchmark. `num_parameters` is also
  inconsistent (`w4`, `w8` 979,998,720: the packed GPTQ buffers were not counted; `w8a8`
  3,754,622,976). Kernel: `gptqmodel.nn_modules.qlinear.torch.TorchLinear` (252 modules;
  dequantizes in PyTorch), warm latency `w4` 1.49 s, `w8` 1.47 s, `w8a8` 2.35 s (development
  timing). Fixed in code (2026-11-15); the benchmark is re-measured from the hand-off with
  `--only benchmark` (section 3), and that `efficiency.csv` replaces this one as a dated
  re-measurement. The validation and test files stay as committed.
- Hand-off: private dataset `e3-seed0-handoff` (account 3, `alexbd79`), holding
  `E3_seed0_quantized` (4.34 GB) and `E3_seed0_outcomes`.
- **Re-measurement of the benchmark, reported by Soheil on 2026-11-16 (account 3, commit
  4f54655, `--only benchmark` from `e3-seed0-handoff`):** the three `efficiency.csv` files were
  replaced (SHA-256 checked against the attached files). Peak memory, new (old):
  `w4` 3,517,358,496 (9,075,524,096), `w8` 4,915,454,496 (10,473,628,160), `w8a8` 4,834,948,768
  (10,397,130,240) bytes; each peak is about 0.11 GB above its `state_bytes` (3,405,009,312;
  4,803,105,312; 4,734,714,528), as E2's is. `num_parameters` 3,754,622,976 for all three (the
  logical count; old `w4` / `w8` 979,998,720). `benchmark_excluded_bytes` 8,917,088,
  8,925,152 and 12,932,960 (under 13 MB: a fresh process, nothing left by the swap).
  Warm latency `w4` 1.52 s, `w8` 1.59 s, `w8a8` 2.47 s (TorchLinear for `w4` / `w8`, kept by
  decision of 2026-11-16). The validation and test files stay as committed.
- Anything unusual: nothing else reported.

**E3 `awq_w4` seed 0, received 2026-11-24 (committed unchanged, SHA-256 checked; no test number
is read in this record).** All steps ok. Six files under `results/E3/awq_w4/nobudget/seed0/`:
`metrics.csv` (119 rows; `w4`'s names except `quantization_damping_retries`, which AWQ has not),
`metrics_test.csv`, `metrics_test_unfiltered.csv` (119 rows each, the non-finite drop rows
included), `efficiency.csv`, `efficiency_setup.json` (252 `AwqTorchLinear` modules, no kernel
problem), `environment.json`. Quantize, validation and benchmark 199 min; test 105 min;
unfiltered test 129 min. Hand-offs `E3_seed0_awq_w4_quantized` (3.41 GB) and
`E3_seed0_awq_w4_outcomes`, saved as `e3-seed0-awq`.

- **Speed:** `AwqTorchLinear` is about 3x slower than `w4`'s `TorchLinear` in the evaluation
  passes. It dequantizes every weight matrix to fp16 on each forward call (below), so the
  latency comparison with `w4` is kernel for kernel, as decided, and says so.
- **Peak memory (checked 2026-11-24).** `peak_memory_bytes` 4,097,587,360 against `w4`'s
  3,517,358,496 (+0.580e9). It is **not** an untied embedding or an extra `lm_head` copy:
  `state_bytes` is 3,401,638,560 against `w4`'s 3,405,009,312 (the weights resident before the
  timed passes are the same size; `lm_head` is not quantized by either, and the tied matrix
  is held once), and `benchmark_excluded_bytes` is 22,368 against 8,917,088 (both small).
  The difference is transient, above the resident state: AWQ peaks 0.696e9 above
  `benchmark_live_before_bytes`, `w4` 0.103e9. Cause, in the pinned GPTQModel 7.6.0 source:
  `AwqTorchLinear.forward` calls `dequantize_gemm` on every call, and its 4-bit unpacking shifts
  the int32 codes by an int64 `torch.arange`, so the unpacked codes, the zero points expanded
  to every row and their difference are int64 tensors of the full matrix (8 bytes per weight)
  before the fp16 result. Measured on CPU with the real shapes (every tensor the call allocates,
  tracked until freed): a 2,048 x 11,008 MLP projection peaks at 0.643e9 bytes while being
  dequantized (fp16 result 0.045e9); a 2,048 x 2,048 projection 0.120e9. That is genuine
  overhead of this kernel (its on-the-fly dequantization), not of AWQ as a method and not of
  the checkpoint; the closeness to the 0.62e9 embedding size is a coincidence. Reported as
  measured; nothing is re-run. A kernel that unpacks in int32 or caches the fp16 weights would
  change the peak (and the latency), which would be another arm.
