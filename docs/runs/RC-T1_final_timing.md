# Run card RC-T1: final timing of every arm on the rented GPU

## 1. What and why

- Stage: S11
- Models: the 15 rows of table T5 at seed 0: E0, E1, E2, E3 (`w8`, `w4`, `w8a8`, `awq_w4`), E4, E5 (3 criteria), E6, E7
  and E8 at B2, and E9. Nothing is trained or evaluated.
- Purpose: T5 reports parameters, peak memory, cold and warm latency, throughput and the low-precision kernel check, all
  measured on one rented GPU with the pre-registered protocol. The Kaggle T4 numbers of the other cards are development
  numbers; the budgets were set with them, and they never enter T5.
- Who: Soheil (the GPU is rented in Soheil's name).
- Status: `ready` (2026-12-27). **First the free part on Kaggle (section 3); rent only after it has passed.**

**Decided by Soheil on 2026-12-27** (pre-registration section 10, note of that day): one NVIDIA L4 (24 GB), the same machine
for every run; fp16; all 15 rows; no file size in T5; "n/a" in the kernel column for models that are not quantized; T4 and L4
numbers never mixed. **If no L4 can be rented, stop and ask.** Do not take an "L40" or "L40S": other cards.

## 2. What is needed, and what it costs

**The datasets.** All are private Kaggle datasets on three accounts. Soheil's login reads all of them, because the owners shared
theirs with `soheiljafarifard`; no other login is used.

| Dataset | For | Size |
|---|---|---|
| `soheiljafarifard/medcompress-data` | the questions and images (32 validation images are read) | 0.42 GB |
| `soheiljafarifard/e0-teacher-adapter` | E0, E9 | not recorded (an adapter) |
| `soheiljafarifard/e9-seed0-quantized` | E9 | 3.47 GB |
| `soheiljafarifard/e2-seed0-adapter` | E2 and every arm made from it | about 0.12 GB |
| `soheiljafarifard/1-seed0-adapter` | E1 (its title is `e1-seed0-adapter`) | about 0.12 GB |
| `alexbd79/e3-seed0-handoff` | E3 `w8`, `w4`, `w8a8` | 4.34 GB |
| `alexbd79/e3-seed0-awq` | E3 `awq_w4` | 3.41 GB |
| `soheiljafarifard/e4-seed0-quantized` | E4 | about 1.5 GB (estimate) |
| `soheiljafarifard/g2-b2-seed0-pruned-s1a` | E5 magnitude | 5.95 GB |
| `soheiljafarifard/g2-b2-seed0-pruned-s1b` | E5 activation | 6.00 GB |
| `alexbd79/g2-b2-seed0-pruned-s2` | E5 Taylor, E6 | 11.97 GB |
| `soheiljafarifard/g2-b2-seed0-pruned-s4` | E7, E8 | 6.03 GB |
| `stamir/e8-b2-seed0` | E8 | 1.08 GB |
| `Qwen2.5-VL-3B` and `-7B` (public, Hugging Face, no login) | the base models | about 7.5 and 16.6 GB |

**No PolypGen file goes to the rented machine.** The script takes only the datasets above and stops if one of them lists a
PolypGen file. The shared data are downloaded whole (their manifest covers all files); the timing reads 32 validation images.

| | Expected | Where it comes from |
|---|---|---|
| Download | **about 70 GB** | the table above; step A1 prints the exact total before anything is rented |
| Timing | **3 to 4 h** | 13 of the 15 were timed on the T4: 2.7 h, of which E3 `awq_w4` 1.3 h; E0, E1 and loading are estimated. The L4 may be faster; nobody has measured it here |
| Set-up and download on the machine | 1 to 1.5 h | a guess; it depends on the machine's network |
| Price | about 4 USD for 6 h | Runpod's pages showed 0.69 USD per hour for an L4 (Secure Cloud) on 2026-12-27; check the price shown |

**What was tested, and what was not.** The runner's logic is tested here without a GPU. Never tried so far: this script on a
real GPU (step A2 does that), the 7B on a single card (E0 and E9; they run first, so a problem shows early), and our library
versions on Runpod's image (step C2 checks them before the large download). The exact name the driver gives the card,
`NVIDIA L4`, is expected, not seen: if C2 stops on an L4 because of its name, send the line; it is not the wrong card. The
buttons of Kaggle's token page and Runpod's disk-size fields may be worded differently from here.

## 3. Part A: free, on Kaggle, before renting

One private notebook on Soheil's account: accelerator **GPU T4 x2**, Internet **on**. **No dataset is attached:** the cell
downloads them as the rented machine will.

**The login is a new-style token, as on the rented machine,** so that this login is tried for free too: Kaggle, **Settings**,
**API**, **Generate New Token** (`kaggle.com/settings/api`). Save it as the Secret `KAGGLE_API_TOKEN` and attach **only that one** to
this notebook, not `KAGGLE_USERNAME` and `KAGGLE_KEY` (the script would take those first). When the dry run has passed, delete
the Secret and the token. Then Save Version, Save & Run All.

It downloads about 70 GB to Kaggle's temporary disk (nothing of it lands in the output), and takes every model through
the whole way with one timed pass instead of five. **Its numbers are no results:** the files are called
`efficiency_dry_run.csv`, and no table reads them. Expected: 2 to 3 h of the weekly GPU quota (an estimate).

```bash
%%bash
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do                                             # GitHub can fail briefly (a 504)
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times; nothing ran; rerun the cell"; exit 1; }
cd medvlm-compression-audit && echo "commit: $(git log -1 --format=%H)"
pip install -q -r requirements/base.txt -r requirements/train.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six
export HF_HOME=/kaggle/temp/hf PYTHONUNBUFFERED=1
W=/kaggle/temp/rct1; T="python scripts/final_timing.py"
$T sizes || exit 1                                               # A1: every dataset readable, the exact total
$T check --work $W --dry-run || exit 1
$T download --work $W || exit 1
$T run --work $W --dry-run                                       # A2: every model, one timed pass
$T pack --work $W --dry-run
cp $W/dry_run_RC-T1*.zip /kaggle/working/
```

**Pass:** `TOTAL <n> GB to download`, `CHECK OK`, `DOWNLOAD OK`, 15 lines ending in `PASS`, `RUN OK: 15 models` and
`PACK OK: .../dry_run_RC-T1.zip`. **Send that zip to the research lead and wait for the go.** After a `STOP:` or a `FAIL`,
send the lines and rent nothing.

If `sizes` says that the login cannot read a dataset, its owner adds `soheiljafarifard` on the dataset's Sharing tab.

## 4. Part B: rent the machine

The steps below are for **Runpod** (chosen because it rents an L4 by the second and has a terminal in the browser; its pages were
read on 2026-12-27, the console itself was not opened). Another provider works if it gives one whole L4, 30 GB of RAM or
more, a Linux image with PyTorch 2.8 or newer, and a terminal.

1. Make an account at `console.runpod.io` (your own password and payment method). Add **10 USD** of credit and leave auto-pay
   off. When the balance reaches 0 the machine is deleted with everything on it, so do not start with less.
2. **+ New**, then **Pod**.
3. **Template:** the official **Runpod PyTorch** one, with **PyTorch 2.8 or newer** (Python 3.10 or newer, CUDA 12.8 or newer).
   Leave **Start Jupyter notebook** on.
4. **Compute:** in **Filter** set the cloud type to **Secure**; pick **L4**, 24 GB, **one** GPU, on demand.
   Read the name twice: not L40, not L40S.
5. **Storage:** container disk **40 GB**, volume disk **130 GB** (mounted at `/workspace`).
6. Set **no** environment variable and no secret there: the provider would store it.
7. Check the price in **Summary**, then **Deploy Pod**.
8. When it runs: open the pod, **Jupyter Lab** under HTTP Services, then a **Terminal** from its launcher. Type every command of
   part C there, in the same terminal. In a new one, first repeat `cd /workspace/medvlm-compression-audit` and the `export` line
   of C2.

**Never press Stop, and do not edit the pod, before the end:** both clear the installed libraries, and the next start can be on
another machine.

## 5. Part C: on the machine

**C1. Look at the GPU.**

```bash
nvidia-smi
```

It must say `NVIDIA L4`, about `23034MiB` in total, memory in use near `0MiB`, `0%` load, and no process.

**Is nothing else running on it?** The process list can be empty inside a container although something runs, so the memory and the
load count too. The script therefore reads all three itself, five times one second apart, before **and** after each model.
More than 100 MiB in use, any load or any process stops it, and a model timed next to something else is thrown away. So keep
no notebook with a loaded model open, and run nothing else until `RUN OK`.

**C2. Install and check, before any large download.**

```bash
cd /workspace && git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit && git log -1 --format=%H
pip install -q -r requirements/base.txt -r requirements/train.txt && pip install -q -e . --no-deps && pip install -q "kaggle==2.2.5" six
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
python scripts/final_timing.py check
```

**Pass:** the last line is `CHECK OK`. After a `STOP:` or an error, send the lines and terminate the pod (part D); it has cost
a few cents.

**C3. The Kaggle login, kept off the disk.** On your own computer, open Kaggle, **Settings**, **API**, **Generate New Token**.
Use a new one, not the key in the notebooks' Secrets, and note which it is (a name such as `rct1`, if the page asks for one):
it is deleted in C4. Then in the terminal:

```bash
unset KAGGLE_USERNAME KAGGLE_KEY
read -rsp "Kaggle token: " KAGGLE_API_TOKEN && export KAGGLE_API_TOKEN && echo
```

Paste the token and press Enter; nothing is shown. It is now only in this terminal's memory: `read` puts it neither on the screen
nor in the history. Never type it into a command, a file, a notebook cell or a pod setting, and never save a `kaggle.json`.

**C4. Download (about 70 GB), then remove the login at once.**

```bash
python scripts/final_timing.py download
```

**Pass:** one `verified` line per dataset, two base models, `DOWNLOAD OK`. If it stops half way, run the same line again: finished
datasets are kept. Then:

```bash
unset KAGGLE_API_TOKEN; find ~/.kaggle ~/.config/kaggle -type f 2>/dev/null
```

The second command must print nothing (an empty folder may exist; no file). **Now delete this token on Kaggle** (Settings, API). The timing needs no login, and the
script gives none to the timed processes.

**C5. Time the 15 models (3 to 4 h).**

```bash
nohup python scripts/final_timing.py run > /workspace/run.txt 2>&1 &
tail -f /workspace/run.txt
```

`nohup` keeps it going if the browser closes; Ctrl+C ends only the `tail`. One line per model, `PASS` with its minutes. **E0 and E9
come first.** If one of them fails, send its line and `/workspace/rct1/logs/E0.txt` (or `E9.txt`) at once and stop the run with
`pkill -f final_timing.py; pkill -f 07_benchmark_efficiency.py`: the machine costs money while it waits. E3 `awq_w4` is last and takes the longest. After a stop, the same command
continues with the models still missing.

**C6. Check and pack.**

```bash
python scripts/final_timing.py verify
python scripts/final_timing.py pack
```

**Pass:** 15 times `PASS`, `same machine: PASS`, `ALL PASS (15 models)` and `PACK OK: /workspace/rct1/results_RC-T1.zip`. A zip named
`results_RC-T1_INCOMPLETE.zip` says that something is missing: send it and wait before you delete the machine.

**C7. Take the zip home.** In Jupyter Lab's file list open `rct1`, right-click `results_RC-T1.zip`, **Download**. (Or
`runpodctl send /workspace/rct1/results_RC-T1.zip`, and the `receive` line it prints on your computer.) Open the zip on your
computer: it must hold 15 `efficiency_final.csv`.

## 6. Part D: the end

1. The zip is on your computer and opens.
2. Remove the models and the data, then the machine:

   ```bash
   rm -rf /workspace/rct1 /workspace/hf /workspace/medvlm-compression-audit ~/.kaggle ~/.config/kaggle
   ```

   In the console: the pod, **Stop**, then **Terminate** (the bin), and confirm. **Stop alone is not enough:** the disk stays, with
   the models, and costs money. The Pods page must be empty afterwards.
3. On Kaggle, Settings, API: the tokens made for this card are gone.
4. Send the zip.

## 7. What is committed

From the zip, unchanged: for each model `efficiency_final.csv`, `efficiency_final_setup.json` and `environment_final.json` in its
folder of `results/` (the development files beside them stay as they are), and `docs/runs/reports/run_report_RC-T1.md`. The logs
are not committed. Then the summaries and T5 are rebuilt.

## 8. Pass criteria (decided before the run; `verify` checks all of them)

| Check | Where | Pass if |
|---|---|---|
| The rented GPU was used | `hardware` in every `efficiency_final_setup.json` | one GPU, the one named in `hardware.final_timing`, for every run; one UUID and one driver in the GPU log |
| Same protocol everywhere | `protocol` in every `efficiency_final_setup.json` | identical in every file: batch 1, up to 46 new tokens, 32 images, 3 warm-up and 5 timed passes |
| Quantized arms really run low-precision code | `final:low_precision_kernels_ok` for E3, E4, E8, E9 | 1 (a 0 is reported and the arm is not called quantized, pre-registration section 6) |
| Peak memory and times measured | `final:peak_memory_bytes`, the latencies and the throughput | present in every file |

Stage 07 itself refuses the final timing on any other GPU, before a model is loaded.

## 9. Run report (filled by the person who ran it)

- Run by / date / GPU provider:
- Dry run on Kaggle (date, `TOTAL` line, result):
- Commit actually used:
- GPU name and driver, total GPU hours and the real cost:
- Anything unusual (errors, retries, other load on the machine):
