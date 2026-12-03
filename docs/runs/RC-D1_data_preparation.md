# Run card RC-D1: data preparation (Kvasir-VQA-x1 + Kvasir-SEG)

## 1. What and why

- Stage: S03
- Experiments: none (data only)
- Purpose:
  - download the data into your own Kaggle session;
  - **re-split all 6,449 images by image** (D02 amendment of 2026-10-18; the official split is
    by question, so 3,821 of its 4,058 test images are also training images): near-duplicate
    images are grouped first, and whole groups go to train / validation / test, 70 / 15 / 15 %
    of the images, stratified by finding answer and by Kvasir-SEG mask;
  - group near-duplicates by **image embeddings** (D02 amendment 3 of 2026-10-19): a pair of
    images is joined when the cosine of their embeddings (or their crop correlation) reaches
    the rule chosen on human labels (RC-D1-embed, RC-D1-label). Runs 2 and 3 showed that the
    dHash and the crop correlation both miss true copies (section 5);
  - link Kvasir-SEG masks to the VQA images;
  - report **aggregate counts only**, so the finding list, prevalence groups, label rules and
    size thresholds can be pre-registered;
  - write **one shared-data folder** (the images, the rows, Kvasir-SEG and the private RC-D1
    files, with a SHA-256 manifest) that every later card attaches as a private Kaggle dataset.
- Who: **Soheil** (decision of 2026-10-17).
- Status: `done` (2026-10-29): **run 4b** is the accepted first pass (section 5): rule
  `full:0.92:or_crop:0.80`, held-out filter F 0.86, `split_sha256` 54dfa70a.... The shared data
  are the private Kaggle dataset `medcompress-data`; every later card attaches it.
  - Pass 2 (the counts with the label values) follows once the label values are confirmed.
  - Runs 1, 2, 3 and 4 and both sweeps are recorded in section 5. Nothing from them is used but
    the swept rule's groups and the filter at F = 0.86.

## 2. Requirements

- Platform: Kaggle notebook, **CPU is enough**, Internet **on** (Settings -> Internet).
- Repository commit to run from: latest `research-loop` (write the commit in section 5).
- Dataset access and licences:
  - **Kvasir-VQA and Kvasir-VQA-x1** download from the Hugging Face hub in the notebook.
    Licence: CC BY-NC 4.0 (non-commercial use, with attribution).
  - **Kvasir-SEG**, by the browser route (run 1: `wget` from datasets.simula.no failed on Kaggle,
    because the certificate chain could not be verified):
    1. Download `kvasir-seg.zip` in your browser from <https://datasets.simula.no/kvasir-seg/>.
    2. Upload it as a **private** Kaggle dataset.
    3. Attach it to the notebook (**Add Input**).

    The notebook finds the folder that holds `images/` and `masks/` with `find`: no dataset
    name is written anywhere. Run 1 found it at
    `/kaggle/input/datasets/<user>/kvasir-seg/Kvasir-SEG`, with 1,000 images and 1,000 masks.
    Licence: research and educational use only.
  - The shared-data folder holds copies of these images. It stays a **private** dataset,
    shared with the team's three Kaggle accounts only (Soheil, Amir, Farzan), never public. The
    manifest records both licences and this rule.
- **The steps of D02 amendment 3.**
  1. **RC-D1-embed** (its own card, CPU): embeddings, candidate pairs, about 300 pairs to label
     on numbered sheets without scores.
  2. **The labels** (card RC-D1-label): two raters label every pair `same_scene`,
     `different` or `unsure`, each on their own; then the scoring step computes Cohen's kappa
     and every rule's sensitivity and precision, and chooses the rule. The chosen rule is
     committed as numbers in `results/data/near_duplicate_labels.csv`.
  3. **Run 4** (section 3b): the split with the chosen rule. It writes the shared data, the
     counts, the strict test subset and a final contact sheet with three bands of cross-split
     pairs. Attach that sheet to the report and say what you see in each band.
  4. **Pass 2** (CPU, minutes): the label values of the abnormality question
     (`configs/data/kvasir_vqa_x1.yaml`, `values: {}`) are still empty, so run 4 writes the
     answer values per split (`answer_count:<rule>:<value>:<split>`) but no `positives:*` or
     `prevalence:*`. The agent proposes the label values from these counts; the team confirms;
     pass 2 then recounts from the attached shared data with the same settings (attach
     RC-D1-embed's output too: `--embed-dir`). It stops if the splits do not hash as in run 4.
- Expected runtime of run 4 (**estimate**): about 20 to 30 minutes with RC-D1-embed's output
  attached:
  - the export, about 9 minutes in run 1;
  - reading, grouping and splitting as in runs 2 and 3, plus the cross-split cosines;
  - if the chosen rule has a crop part, the all-pairs crop pass (199 s here on 4 CPU cores);
  - hashing the folder for the manifest (not measured).

  Without the attached embeddings, add the embedding time of RC-D1-embed (about 20 to 50
  minutes on CPU, an estimate).

Settings (pre-registration items; decided before any model result, D02 amendments of
2026-10-18 and 2026-10-19):

| Setting | Value | Why |
|---|---|---|
| `--split-seed` | `20261012` | any fixed integer; recorded in the pre-registration |
| `near_duplicates.rule` | `labelled` | the joining rule is read from `results/data/near_duplicate_labels.csv` (`labels:chosen:*`), written by RC-D1-label's scoring; run 4 stops with exit code 4 until it is committed |
| the rule family | a cosine of at least t (0.50 to 0.99 by 0.01) in the full view, the centre view or the larger of the two, alone or OR a crop correlation of at least 0.65 or 0.80 (450 rules) | fixed in advance; the choice is the highest sensitivity with precision >= 0.5 on the labels, within the guard (card RC-D1-label) |
| `near_duplicates.embedding` | model `facebook/dinov2-small`, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, licence apache-2.0 (the hub record; pinned from RC-D1-embed, 2026-10-19; run 4 refuses another); two views (whole image; central 60 %), 224 x 224, the model's own normalisation, the pooled output, L2-normalised | `data/embeddings.py` |
| `max_group_fraction` | `0.10` | chaining guard: run 4 STOPS (exit code 7) if one group holds more than 10 % of the images (644 of 6,449); a group needs at least 3 images to chain |
| `strict_margin` | `0.05` | the strict test subset: the test images whose most similar training image stays below the chosen threshold minus 0.05 (and below its crop level minus 0.05, if the rule has one) |
| `--close-bits` | `4` | names the band of very close pairs (0-4 of 64 dHash bits) that is reported; nothing is joined on the dHash alone |
| crop measure | the central 60 %, grey, 32 x 32, a 4 px blur subtracted, shifts up to 3 px; highest Pearson correlation | the crop part of a combined rule and the sheet's crop band (D02 amendment 2) |
| `--mask-threshold` | `4` | max differing bits to link a Kvasir-SEG image to a VQA image |
| split ratios | 70 / 15 / 15 % of the images | `split_ratios` in `configs/data/kvasir_vqa_x1.yaml` |

How the groups are made (`data/candidates.py`, `data/prepare.py`, CPU-tested):
1. The chosen rule is applied to **all pairs** of the 6,449 images, not only to candidates:
   every pair whose cosine in the rule's view reaches the threshold (and, for a combined rule,
   every pair whose crop correlation reaches the crop level) is joined.
2. The joined pairs make groups (connected components): if a~b and b~c, a, b and c are one
   group.
3. The chaining guard: STOP and report if the largest group holds more than 10 % of the images.

How the groups are split (`data/splits.py: assign_groups_stratified`, CPU-tested; unchanged):
1. The groups are put in a seeded order.
2. Labels (the answer values of the finding question, and "has a Kvasir-SEG mask") are taken
   from the rarest to the most common. A label carried by at least three groups first gets one
   group in each split that has none.
3. Each remaining group of a label goes to the split furthest below its share of that label.
4. Groups without a label fill the image targets.

Checks after the split (in `summary.csv`, section 3b):
- no validation or test image has a joined pair with a training image (zero by construction;
  the run stops otherwise);
- the pairs within 4 bits that are not joined, in all and across splits (reported);
- for each held-out image: its dHash distance, crop correlation and cosine to the training
  split (histograms);
- the **strict test subset** (pre-registered sensitivity analysis): its images and QA rows.
  The comparisons are reported again on it (`scripts/09_compare_arms.py --strict`).

Limitation: HyperKvasir has no patient IDs. Images of the same patient taken at different
moments can still fall into different splits (data card).

## 3. Commands

### 3a. The calibration step (before run 3): done 2026-10-19

Kept for the record and for a rerun. Attach run 2's shared-data dataset if you saved it (it
holds the same 6,449 images). If not, attach nothing: the step exports the images first.
Internet on. Since 2026-10-19 the table and the sheet follow the final rule (no automatic join
within 4 bits); the committed calibration file was made with the old rule.

**Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-D1-calibrate"`,
`SEED = None`, `DATA = "/kaggle/input/<run-2-shared-data>"` (or `None` to export first),
`FROM = []`, `EXTRA = []`. Or by hand, in one CPU notebook:

```bash
git clone -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit && git log -1 --format=%H        # write this in section 5
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone,
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints  # so removing the clone keeps
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache              # every output
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps && pip install -q datasets

DATA=/kaggle/input/<run-2-shared-data>                        # verified first (SHA-256)
# without run 2's shared data, export first (about 9 minutes in run 1):
#   DATA=/kaggle/working/medcompress_data/data
#   python scripts/prepare_data.py export --data-root $DATA
python scripts/prepare_data.py calibrate --data-root $DATA --split-seed 20261012 \
    --close-bits 4 --sheet-dir /kaggle/working/rc_d1_sheets 2>&1 | tee rc_d1_calibration.txt
```

What it prints (aggregate counts only): the settings; the candidate pairs by dHash distance
(0 to 12 bits); the crop correlation in bins of 0.05 for pairs at 0-4, 5-8 and 9-12 bits and
for 2,000 random pairs beyond 12 bits (the controls); the controls' median, 99th percentile and
maximum; for each threshold from 0.30 to 0.95: the joined pairs, the 0-4 bit pairs left apart,
the groups, the largest group and its share, the guard, and the controls at or above it; a
provisional proposal (a starting point to check by eye, not a decision).

The contact sheet `/kaggle/working/rc_d1_sheets/rc_d1_calibration_pairs.png` (private: it
shows dataset images; **never commit it**) has four bands, each pair side by side with the crop
drawn as a yellow box: the 8 candidate pairs just below the threshold (not joined), the 8 just
above it (joined), 4 random controls, and the 0-4 bit pairs left apart (highest correlation
first). `--threshold 0.80` redraws it at another value.

How 0.65 was chosen (2026-10-19, section 5): a missed duplicate puts a copy of a training image
into validation or test (expensive); a wrong join only puts two images in the same split
(cheap, as long as no giant group forms). So the threshold sits in the valley of the bimodal
5-8 bit distribution, not at the provisional proposal 0.80, which missed a same-scene pair.

### 3b. Run 4 (after RC-D1-label): done 2026-10-28, NOT accepted (section 5)

Kept as the record of run 4, and for the bands of the final contact sheet and the rows of
`results/data/summary.csv`, which run 4b shares. Do not run it again: use sections 3d and 3e.

Before it: the chosen rule is committed (`results/data/near_duplicate_labels.csv`), and the
agent has pinned the embedding revision RC-D1-embed printed.

Attach Kvasir-SEG and RC-D1-embed's dataset (not run 2's or run 3's shared data: the copy step
looks for a folder with `images/` and `masks/` under `/kaggle/input`). Internet on (the export).

**Unattended (Save & Run All):** `notebooks/run_card.ipynb`, cell 1:

```python
CARD = "RC-D1"
SEED = None
DATA = None
FROM = []
COMMIT = None
EXTRA = ["--embed-dir", "/kaggle/input/rc-d1-embed"]
```

The runner finds the attached Kvasir-SEG folder itself, runs the five steps below (the export,
the Kvasir-SEG copy, `prepare` with the chosen rule and the attached embeddings, the bundle and
its check) and prints section 5. Or by hand, in one CPU notebook:

```bash
git clone -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit && git log -1 --format=%H        # write this in section 5
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone,
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints  # so removing the clone keeps
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache              # every output
grep "labels:chosen" results/data/near_duplicate_labels.csv  # the chosen rule must be there
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps && pip install -q datasets

export SHARED=/kaggle/working/medcompress_data                # data/ + private/, outside the repo
python scripts/prepare_data.py export --data-root $SHARED/data

# Kvasir-SEG: the attached folder that holds images/ and masks/ (found, not named)
SEG=$(dirname "$(find /kaggle/input -type d -name masks -path '*Kvasir-SEG*' | head -n 1)")
echo "Kvasir-SEG at: $SEG"; ls "$SEG/images" | wc -l; ls "$SEG/masks" | wc -l   # 1000 and 1000
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; \
from medcompress.utils.kaggle import copy_kvasir_seg; \
copy_kvasir_seg(Path('$SEG'), Path('$SHARED/data'))"

python scripts/prepare_data.py prepare --data-root $SHARED/data --private-dir $SHARED/private \
    --split-seed 20261012 --close-bits 4 --mask-threshold 4 \
    --embed-dir /kaggle/input/rc-d1-embed \
    --sheet-dir /kaggle/working/rc_d1_sheets                  # exit 7 = the chaining guard: STOP
python scripts/prepare_data.py bundle --bundle-dir $SHARED    # SHA-256 manifest of every file
python scripts/prepare_data.py verify --data-root $SHARED     # must print OK
python -m pytest -q tests/test_results.py                     # must pass before you commit
```

If `prepare` stops with exit code 7 ("STOP: the largest near-duplicate group holds ..."), do
not change any setting: paste the message back. Exit code 4 means the chosen rule is not
committed yet, or the attached embeddings do not fit the pinned revision.

**Paste back:**
- the line `groups ..., largest ... (...%); held-out images with a confirmed duplicate in
  train: 0; pairs within 4 bits not joined: ... (... across splits)`;
- the line `strict test subset: ... images (...% of the test images), ... QA rows; margin 0.05`;
- the hashes printed at the end (`split_sha256`, manifests, the bundle's file count);
- the final contact sheet `/kaggle/working/rc_d1_sheets/rc_d1_final_cross_split_pairs.png`,
  attached to the report (private; **never commit it**), with one line per band: how many
  pairs, if any, show the same scene.

The final contact sheet has three bands, all pairs across splits, each with its score, crop
correlation, dHash distance and splits:
1. the 24 with the highest cosine in the chosen rule's view;
2. the 24 with the highest crop correlation;
3. the 24 closest by the dHash distance.

All should be different scenes. **It is the deciding check.** If same-scene pairs appear,
report them: the split is not accepted, and the team decides what follows (D02 amendment 3
fixes no further fallback).

What `results/data/summary.csv` holds after run 4 (aggregate counts only; experiment `DATA`):

| Rows | What |
|---|---|
| `images:all`, `groups:total`, `groups:multi_image`, `groups:largest`, `groups:largest_fraction`, `images_in_multi_image_groups`, `groups:size:<1, 2, 3, 4, 5, 6_to_10, 11_to_50, 51_to_100, 101_or_more>`, `groups:<split>` | the near-duplicate groups |
| `near_duplicates:rule:view_code`, `:rule:threshold`, `:rule:crop_threshold` | the chosen rule (view 1 full, 2 centre, 3 the larger; crop -1 = none) |
| `near_duplicates:<setting>`, `near_duplicates:strict_margin` | the settings used (`close_bits`, `max_group_fraction`, the crop) |
| `near_duplicates:joined_pairs` | the pairs the rule joins over all pairs of images |
| `near_duplicates:close_pairs`, `:close_pairs_joined`, `:close_pairs_not_joined`, `:close_pairs_not_joined:cross_split` | the 0-4 bit pairs, and those the crop left apart (in all and across splits) |
| `qa_rows:<split>`, `images:<split>`, `image_fraction:<split>`, `masked_images:<split>` | the size of each split |
| `val_test_confirmed_duplicates_of_train`, `confirmed_duplicates_of_train:<val/test>` | must be 0 |
| `val_test_close_dhash_to_train` | held-out images with a training image within 4 bits that the crop left apart (reported, not filtered) |
| `min_distance_to_train:<val/test>:0` ... `:17`, `:18_or_more` | the dHash distance of each held-out image to the training split |
| `max_score_to_train:<val/test>:<bin>` | each held-out image's highest crop correlation with a training image, in bins of 0.05 |
| `max_cosine_to_train:<val/test>:<bin>` | each held-out image's highest cosine (the rule's view) with a training image, in bins of 0.05 |
| `strict_test:images`, `:image_fraction_of_test`, `:qa_rows`, `:margin` | the strict test subset (its img_ids are in the private `strict_test.json`) |
| `cross_split_top_cosine:max`, `:min`; `cross_split_top:max_score`, `:min_score`, `:within_candidate_bits`; `cross_split_closest_dhash:min_bits`, `:max_bits`, `:max_score` | the three bands of the final contact sheet |
| `answer_count:<rule>:<value>` and `answer_count:<rule>:<value>:<split>` | the answer values of the finding question, overall and per split (images) |
| `positives:<finding>:<split>`, `prevalence:<finding>` | after the label values are filled (pass 2) |
| `answer_words:p50/p90/p99/max` | on the training split (sets `max_new_tokens`, D04) |
| `masks:linked/ambiguous/unmatched`, `lesion_area_threshold:q1..q3` | Kvasir-SEG links; size strata from the training split |
| `official:images:*`, `official:test_rows:*`, `official:test_only_min_distance_to_train:*` | the official split's overlap (data card, appendix item) |

**Pass 2** (after the agent has committed the label values and the team has confirmed them), a
new CPU notebook:
- attach run 4b's shared data (`medcompress-data`) and the datasets of section 3c, from which
  the embeddings folder is rebuilt as there;
- pass 2 uses run 4b's rule and filter, so that it rebuilds the same split. The runner's plan
  adds them itself.

```bash
python scripts/run_card.py --card RC-D1-counts --embed-dir /kaggle/working/rc_d1_embed
# (the shared data are found by their manifest; by hand: DATA=$(python scripts/find_inputs.py data))
# python scripts/prepare_data.py counts --data-root $DATA \
#     --split-seed 20261012 --close-bits 4 --mask-threshold 4 --embed-dir /kaggle/working/rc_d1_embed \
#     --rule full:0.92:or_crop:0.80 --heldout-filter 0.86
```

### 3c. The rule sweep (D02 amendment 5; CPU, Save & Run All): done 2026-10-28, stopped (section 5)

Run 4 is not accepted (section 5). This one CPU run tries the rules fixed by amendment 5:
- `full:T` OR crop >= 0.80, for T = 0.92, 0.90, 0.88, 0.86 and 0.84, highest first;
- each split is built exactly as `prepare` builds it (seed 20261012, close bits 4, mask
  threshold 4, the attached embeddings);
- for each rule it prints the largest group, the joined pairs and the val/test confirmed
  duplicates, and draws one three-band cross-split sheet (bands as in section 3b);
- a rule over the 10 % guard is marked `OVER THE GUARD` and gets no sheet.

The sweep reads the rule chosen on the either-rater truth from the committed labels file
(`labels:either_rater:rule:*`) and stops (exit code 5) unless it is the sweep's first rule,
`full:0.92:or_crop:0.80`.

**Before you run:**
- Notebook: **CPU**, Internet **on** (the clone, pip and the export).
- Attach (Add Input), private datasets only:
  - `kvasir-seg`;
  - `rc-d1-embed`;
  - `rc-d1-sheets` and `c-d1-sheet-001`.

  The cell rebuilds RC-D1-embed's folder with its 30 labelling sheets: it collects every
  `pairs_*.png` under `/kaggle/input`, as the run 4 cell did. Then the folder's manifest
  check passes; the slugs of the sheet datasets do not matter.
- Run time: not measured. The export took about 9 minutes in run 1. The one crop pass took
  199 s on 6,449 synthetic signatures here (4 CPU cores). Each rule within the guard then runs
  one `prepare`, whose time on Kaggle is not recorded.

**The cell** (Save Version -> Save & Run All; nothing to edit):

```bash
%%bash
set -euo pipefail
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
grep "labels:either_rater:rule" results/data/near_duplicate_labels.csv
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps && pip install -q datasets

# RC-D1-embed's output, with its 30 labelling sheets put back (they were uploaded apart)
EMBED_SRC=$(dirname "$(find /kaggle/input -name embeddings.npz | head -n 1)")
echo "RC-D1-embed at: $EMBED_SRC"
EMBED=/kaggle/working/rc_d1_embed
rm -rf $EMBED && mkdir -p $EMBED/label_sheets && cp -r "$EMBED_SRC"/. $EMBED/
find /kaggle/input -name 'pairs_*.png' -exec cp -n {} $EMBED/label_sheets/ \;
echo "labelling sheets: $(ls $EMBED/label_sheets | wc -l) (must be 30)"

# the data: the export and Kvasir-SEG, as in section 3b
export SHARED=/kaggle/working/medcompress_data
python scripts/prepare_data.py export --data-root $SHARED/data
SEG=$(dirname "$(find /kaggle/input -type d -name masks -path '*Kvasir-SEG*' | head -n 1)")
echo "Kvasir-SEG at: $SEG"; ls "$SEG/images" | wc -l; ls "$SEG/masks" | wc -l   # 1000 and 1000
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; \
from medcompress.utils.kaggle import copy_kvasir_seg; \
copy_kvasir_seg(Path('$SEG'), Path('$SHARED/data'))"

# the sweep: counts to stdout and results/data/near_duplicate_sweep.csv, sheets to rc_d1_sweep/
python scripts/prepare_data.py rule-sweep --data-root $SHARED/data --embed-dir $EMBED \
    --out-dir /kaggle/working/rc_d1_sweep --thresholds 0.92 0.90 0.88 0.86 0.84 --crop 0.80 \
    2>&1 | tee /kaggle/working/rc_d1_sweep.txt
mkdir -p /kaggle/working/results_to_commit/results/data
cp results/data/near_duplicate_sweep.csv /kaggle/working/results_to_commit/results/data/
ls -l /kaggle/working/rc_d1_sweep
rm -rf $SHARED   # the images are not needed in the version's output
```

**Paste back and commit:**
- Paste back the whole printout (`rc_d1_sweep.txt`): the either-rater rule line and one line
  per rule (joined pairs, largest group, within or over the guard, the val/test confirmed
  duplicates, the images per split, `split_sha256`).
- Commit `results/data/near_duplicate_sweep.csv` (aggregate counts only).
- The sheets `rc_d1_sweep/rc_d1_sweep_full_<T>_or_crop_0.80.png` stay private: **never commit
  them**. The team looks at every sheet and writes, per rule and band, how many pairs show the
  same scene (section 5, the sweep's report).
- **The selection, fixed in advance:** the highest T within the guard whose three bands show no
  same-scene pair. If none is clean, stop and report: nothing lower is tried without a new
  recorded decision.

### 3d. The held-out filter sweep (D02 amendment 6; CPU, Save & Run All): done 2026-10-28; F = 0.86 (D02 amendment 7, section 5)

The rule sweep stopped (section 5): its only rule within the guard,
`full:0.92:or_crop:0.80`, was not clean. Amendment 6 keeps that rule's groups and split. After
the split, it removes from validation and test every image that meets one of these:
- its nearest training image has a full-view cosine of at least F;
- or a crop correlation of at least 0.70;
- or a training image lies within 4 dHash bits with a crop correlation of at least 0.50.

Train is never touched, no image moves between splits, and validation/test pairs are only
counted. This one CPU run tries F = 0.90, 0.88, 0.86, 0.84, 0.82 and 0.80. For each F it
prints and writes:
- the validation and test images and QA rows kept, with their fraction of the unfiltered
  split, and the masked test images kept;
- whether the test keeps at least 50 % of its images;
- the validation/test pairs that meet a condition;
- `split_sha256`;
- one three-band sheet of the closest remaining train/val and train/test pairs (24 each).

**Before you run:**
- `results/data/near_duplicate_sweep.csv` (the rule sweep's counts) must be committed: the
  filter sweep checks the rule against it (the cell stops otherwise).
- Notebook: **CPU**, Internet **on**. Attach the same four datasets as for the sweep
  (section 3c): `kvasir-seg`, `rc-d1-embed`, `rc-d1-sheets`, `c-d1-sheet-001`. The cell
  rebuilds RC-D1-embed's folder from the `pairs_*.png` under `/kaggle/input` in the same way.
- Run time (**estimate**):
  - the crop correlations: the held-out similarities once, one unfiltered split, and per F
    its train/val and train/test bands and the val/test count. That is roughly 15 minutes,
    scaled from the measured crop pass (199 s for all pairs of 6,449 synthetic signatures on
    4 CPU cores);
  - plus the export (about 9 minutes in run 1) and the rest of seven `prepare` runs (not
    measured).

**The cell** (Save Version -> Save & Run All; nothing to edit):

```bash
%%bash
set -euo pipefail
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
grep "sweep:full:0.92:or_crop:0.80:within_guard" results/data/near_duplicate_sweep.csv \
    || { echo "commit results/data/near_duplicate_sweep.csv first (D02 amendment 6)"; exit 1; }
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps && pip install -q datasets

# RC-D1-embed's output, with its 30 labelling sheets put back, as in section 3c
EMBED_SRC=$(dirname "$(find /kaggle/input -name embeddings.npz | head -n 1)")
echo "RC-D1-embed at: $EMBED_SRC"
EMBED=/kaggle/working/rc_d1_embed
rm -rf $EMBED && mkdir -p $EMBED/label_sheets && cp -r "$EMBED_SRC"/. $EMBED/
find /kaggle/input -name 'pairs_*.png' -exec cp -n {} $EMBED/label_sheets/ \;
echo "labelling sheets: $(ls $EMBED/label_sheets | wc -l) (must be 30)"

# the data: the export and Kvasir-SEG, as in section 3b
export SHARED=/kaggle/working/medcompress_data
python scripts/prepare_data.py export --data-root $SHARED/data
SEG=$(dirname "$(find /kaggle/input -type d -name masks -path '*Kvasir-SEG*' | head -n 1)")
echo "Kvasir-SEG at: $SEG"; ls "$SEG/images" | wc -l; ls "$SEG/masks" | wc -l   # 1000 and 1000
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; \
from medcompress.utils.kaggle import copy_kvasir_seg; \
copy_kvasir_seg(Path('$SEG'), Path('$SHARED/data'))"

# the filter sweep: counts to stdout and results/data/near_duplicate_filter_sweep.csv,
# sheets to rc_d1_filter/
python scripts/prepare_data.py filter-sweep --data-root $SHARED/data --embed-dir $EMBED \
    --rule full:0.92:or_crop:0.80 --out-dir /kaggle/working/rc_d1_filter \
    --thresholds 0.90 0.88 0.86 0.84 0.82 0.80 2>&1 | tee /kaggle/working/rc_d1_filter.txt
mkdir -p /kaggle/working/results_to_commit/results/data
cp results/data/near_duplicate_filter_sweep.csv /kaggle/working/results_to_commit/results/data/
ls -l /kaggle/working/rc_d1_filter
rm -rf $SHARED   # the images are not needed in the version's output
```

**Paste back and commit:**
- Paste back the whole printout (`rc_d1_filter.txt`):
  - the unfiltered line: images per split and `split_sha256`, which should be the sweep's
    becacdae...;
  - one `held-out filter F ...` line per F.
- Commit `results/data/near_duplicate_filter_sweep.csv` (aggregate counts only).
- The sheets `rc_d1_filter/rc_d1_filter_<F>.png` stay private: **never commit them**. The team
  looks at every sheet and writes, per F and band, how many pairs show the same scene
  (section 5, the filter sweep's report).
- **The selection, fixed in advance:**
  - the highest F whose three bands show no same-scene pair;
  - provided its test keeps at least 50 % of the unfiltered test images (the printout says
    `meets` or `is BELOW`).

  If none qualifies, stop and report.

### 3e. Run 4b (D02 amendments 5, 6 and 7; CPU)

The filter sweep's counts are committed (7222174), and D02 amendment 7 sets F = 0.86: the
lowest F that keeps half of the test images, since none was clean. It runs
`prepare --rule full:0.92:or_crop:0.80 --heldout-filter 0.86`. The command accepts:
- `--rule` only for a rule the committed rule sweep lists within the guard;
- `--heldout-filter` only for an F that the committed filter sweep lists, with that rule, at or
  above the 50 % floor, written with two decimals.

Anything else stops with exit code 5.

What it writes:
- `results/data/summary.csv` records the rule, `near_duplicates:rule_from_sweep` = 1 and the
  filter (`heldout_filter:*`);
- `split_sha256` covers the filtered splits;
- the removed img_ids go to the private `heldout_filter_removed.json`, next to `splits.json`;
- the second test file, `test_unfiltered.json` (private, next to `splits.json`): the filtered
  test with the removed test images added back. Every later card scores each model on it too
  (`test_unfiltered`). Its hash `test_unfiltered_sha256` is printed with the others.

Attach the same datasets as for the sweep. Do not use `CARD = "RC-D1"` in
`notebooks/run_card.ipynb`: its plan has neither flag and would repeat run 4's rule.

**The cell** (nothing to edit: `F` is set to 0.86, as D02 amendment 7 decided):

```bash
%%bash
set -euo pipefail
RULE=full:0.92:or_crop:0.80   # the groups of D02 amendment 6
F=0.86                        # D02 amendment 7: the lowest F that meets the 50 % floor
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
grep "filter_sweep:$F:test_floor_met" results/data/near_duplicate_filter_sweep.csv  # must say 1.0
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps && pip install -q datasets

EMBED_SRC=$(dirname "$(find /kaggle/input -name embeddings.npz | head -n 1)")
EMBED=/kaggle/working/rc_d1_embed
rm -rf $EMBED && mkdir -p $EMBED/label_sheets && cp -r "$EMBED_SRC"/. $EMBED/
find /kaggle/input -name 'pairs_*.png' -exec cp -n {} $EMBED/label_sheets/ \;
echo "labelling sheets: $(ls $EMBED/label_sheets | wc -l) (must be 30)"

export SHARED=/kaggle/working/medcompress_data
python scripts/prepare_data.py export --data-root $SHARED/data
SEG=$(dirname "$(find /kaggle/input -type d -name masks -path '*Kvasir-SEG*' | head -n 1)")
echo "Kvasir-SEG at: $SEG"; ls "$SEG/images" | wc -l; ls "$SEG/masks" | wc -l   # 1000 and 1000
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; \
from medcompress.utils.kaggle import copy_kvasir_seg; \
copy_kvasir_seg(Path('$SEG'), Path('$SHARED/data'))"

python scripts/prepare_data.py prepare --data-root $SHARED/data --private-dir $SHARED/private \
    --split-seed 20261012 --close-bits 4 --mask-threshold 4 --embed-dir $EMBED \
    --rule "$RULE" --heldout-filter "$F" \
    --sheet-dir /kaggle/working/rc_d1_sheets 2>&1 | tee /kaggle/working/rc_d1_run4b.txt
python scripts/prepare_data.py bundle --bundle-dir $SHARED    # SHA-256 manifest of every file
python scripts/prepare_data.py verify --data-root $SHARED     # must print OK
python -m pytest -q tests/test_results.py                     # must pass before you commit
mkdir -p /kaggle/working/results_to_commit/results/data
cp results/data/summary.csv /kaggle/working/results_to_commit/results/data/
```

**Paste back** what section 3b asks for, and the `held-out filter F ...` line. Check that:
- the `split_sha256` is the one the filter sweep printed for this F (the same filtered split);
- the final contact sheet `/kaggle/working/rc_d1_sheets/rc_d1_final_cross_split_pairs.png`
  (train/val and train/test pairs only) is checked the same way: per band, how many pairs
  show the same scene.

Then make the shared data a private dataset (section 4), under a new name (for example
`medcompress-data-run4b`). Commit `results/data/summary.csv` (it replaces run 4's).

## 4. Make the shared data a private Kaggle dataset, and what to commit back

Upload, step by step. Kaggle's button names may differ slightly; the dataset must stay
**Private** throughout.

1. Run run 4 with **Save Version -> Save & Run All** (the unattended notebook), so that
   `/kaggle/working/medcompress_data/` is saved in the version's output.
2. Open the finished version, then its **Output** tab, and create a dataset from the
   `medcompress_data` folder (**New Dataset**). Name it, for example, `medcompress-data`, and set
   **Private**. Do not use a public dataset, and do not upload it anywhere else. If the
   datasets of runs 2 or 3 exist, give run 4's a new name (for example `medcompress-data-run4`)
   or delete the old ones, so nobody attaches their splits by mistake.
3. On the dataset's page, open its settings (**Sharing** / **Collaborators**). Add Amir's and
   Farzan's Kaggle usernames with view access. Keep it Private.
4. Check it from a new notebook: **Add Input** -> the dataset, then run
   `python scripts/prepare_data.py verify --data-root /kaggle/input/<dataset>`. It must print
   `OK`; the runner of every later card does the same check before it starts.
5. Write the dataset's name and the `split_sha256` that `bundle` prints into section 5.

Not known here: the size limit of a notebook output and of a dataset (TODO: check on Kaggle;
the folder is about the size of the images).

What to commit back:
- `results/data/near_duplicate_calibration.csv` (the calibration step; aggregate counts only).
- `results/data/summary.csv` (aggregate counts only; no image names or per-image rows). Pass 2
  replaces it.
- This card with section 5 filled.

Never commit the contact sheets: they show dataset images. Keep them in the notebook output
and attach them to the report.

Never commit the shared-data folder or anything in it. Every later run needs it as the attached
private dataset.

## 5. Run report (filled by the person who ran it)

### Run 1 (2026-10-16/17, Soheil, Kaggle CPU): old split; nothing committed

Run 1 is recorded for the data card; its splits are not used.
- `export`: 6,500 images and both splits, 422 MB on disk, about 9 minutes.
- Kvasir-SEG: `wget` from datasets.simula.no failed on Kaggle (the certificate chain could not
  be verified). The zip was downloaded in a browser and uploaded as a private Kaggle dataset,
  found at `/kaggle/input/datasets/<user>/kvasir-seg/Kvasir-SEG` (1,000 images, 1,000 masks).
- `prepare` with the old split (seed 20261012, dedup 4, mask 4):

  | Split | QA rows | Images | Masked images |
  |---|---|---|---|
  | train | 143,316 | 6,212 | 1,010 |
  | validation | 39 | 39 | 0 |
  | test | 30 | 30 | 0 |

  `duplicates_removed:val_test` 3,989; masks linked 1,010, ambiguous 5, unmatched 12; answer
  words p50 9, p90 18, p99 25, max 36.
- Diagnosis: the official Kvasir-VQA-x1 split is by question, not by image.
  - Images: train 6,212; test 4,058; in both 3,821; test only 237; all 6,449.
  - Test rows: 15,718 of the 15,955 are on shared images; 237 are on test-only images (one row
    each).
  - Smallest dHash distance from each test-only image to any training image (distance: number
    of images): 0: 43, 1: 43, 2: 43, 3: 21, 4: 18, 5: 14, 6: 14, 7: 10, 8: 5, 9: 7, 10: 5,
    11: 1, 12: 6, 13: 1, 14: 4, 15: 1, 17: 1.
  - The dataset paper (arXiv 2506.09958, section 2.3): "Each image-question pair is assigned to
    either the training or test set".
  - The published SimulaMet adapter was trained on the official train split, so it has seen
    almost every image. Hence the re-split, and our own teacher (D01 and D02 amendments).

### Run 2 (reported 2026-10-18, Soheil, Kaggle CPU): 4-bit grouping; nothing committed

Run 2 is recorded for D02 amendment 2; its splits are not used.
- `split_sha256` 024f4abf05a81dffaa1c2b120e3e7bb99456b03fd248ddb6419284a8cf57fde9.

  | Split | Images | Share of images | QA rows | Masked images |
  |---|---|---|---|---|
  | train | 4,518 | 70.06 % | 112,370 | 710 |
  | validation | 965 | 14.96 % | 24,379 | 152 |
  | test | 966 | 14.98 % | 22,458 | 148 |

- Groups (dHash <= 4 bits): 4,457 in all; 398 with more than one image; the largest holds 255
  images; 2,390 images are in multi-image groups.
- `val_test_near_duplicates_of_train` 0 (within 4 bits).
- Smallest dHash distance from each held-out image to any training image (bits: images); every
  held-out image is in these lists:
  - validation: 5: 119, 6: 126, 7: 148, 8: 169, 9: 136, 10: 100, 11: 60, 12: 41, 13: 29,
    14: 13, 15: 16, 16: 6, 17: 2;
  - test: 5: 99, 6: 113, 7: 138, 8: 126, 9: 168, 10: 121, 11: 82, 12: 56, 13: 30, 14: 15,
    15: 13, 16: 4, 18 or more: 1.
- Visual check of the pairs:
  - random pairs have a median distance of 26 bits, and a 5th percentile of 17;
  - 1,038 of the 1,931 validation and test images have a training image within 8 bits;
  - at 5-6 bits, 3 of 8 pairs were the same scene; at 7-8 bits, 2 to 3 of 8; at 9-12 bits, 0
    of 4; random controls 0 of 4;
  - the other pairs looked alike only at 9 x 8 pixels: colour, lumen position, and the
    overlays (text at the top left, a green box at the bottom left).
- Conclusion: the 4-bit rule misses real duplicates, and a larger dHash threshold alone would
  chain unrelated images. Hence the two-stage grouping (D02 amendment 2).
- Rare answer values (images, train / validation / test), for the freeze list only: barretts
  15 / 4 / 3, short-segment barretts 8 / 4 / 1, hemorrhoids 1 / 0 / 0. Run 3's counts replace
  them.

### Calibration step (2026-10-19, Soheil, Kaggle CPU, commit 73f31bc)

Results: `results/data/near_duplicate_calibration.csv` (commit b4cf740). Made with the rule of
that commit: pairs within 4 bits were still joined automatically, so the table's groups include
them.
- 6,449 images; 211,329 candidate pairs within 12 bits (by distance 0 to 12: 337, 620, 899,
  1,274, 1,756, 2,643, 4,218, 7,240, 11,845, 20,005, 31,980, 50,967, 77,545).
- Crop correlation of the 5-8 bit pairs (25,946): bimodal, one mode at 0.15-0.30 (different
  images) and one at 0.80-0.90 (same scene); the valley at 0.60-0.70 (bins 0.60: 731, 0.65:
  671, 0.70: 809).
- 0-4 bit pairs (4,886): 929 score below 0.65 (sum of the committed bins under 0.65).
- Random controls (2,000 pairs beyond 12 bits): median 0.137, 99th percentile 0.420, maximum
  0.808; 2 reach 0.65.
- Largest group: 2,059 images (31.9 %) at 0.55; 428 (6.6 %) at 0.60; 349 (5.4 %) at 0.65; 335
  (5.2 %) at 0.70 and 0.75; 321 (5.0 %) at 0.80. The provisional proposal was 0.80.
- Contact sheet, by eye:
  - just below 0.80 (not joined): 1 of 8 pairs is the same scene (#5, 7 bits, practically
    identical colon frames), so 0.80 misses it;
  - just above 0.80 (joined): 2 of 8 are the same scene (#6, #7); 6 of 8 are different images,
    mostly pale oesophagus images with a similar texture;
  - always joined within 4 bits, lowest correlation: all 4 pairs are clearly different images
    (r = 0.009, 0.042, 0.063, 0.065), so the automatic join links unrelated images and feeds
    chaining;
  - random controls: all different.
- Chosen (D02 amendment 2, final values, 2026-10-19): `min_correlation` 0.65, the valley of the
  bimodal 5-8 bit distribution. A missed duplicate leaks test images into training
  (expensive); a wrong join only puts two images in the same split (cheap, while no giant group
  forms). The automatic join within 4 bits is removed; the guard is 10 %.
- Overlays inside the yellow box: not stated in the report (add it if checked).

### Run 3 (2026-10-19, Soheil, Kaggle CPU, commit 103fbb0): crop rule 0.65; NOT accepted, nothing committed

- `split_sha256` 4a595fdf... (the rest was not reported).
- Images 4,515 / 967 / 967; QA rows 102,639 / 30,438 / 26,130; masked images 658 / 143 / 209.
- Groups 4,176; the largest 241 images (3.7 %). Joined pairs 18,034. Pairs within 4 bits not
  joined: 929 (252 across splits).
- `similar_to_train_beyond_candidates`: validation 125, test 119.
- Cross-split crop scores, top 24: 0.781 to 0.893. The closest cross-split pairs by dHash: 1-2
  bits, with crop scores of at most 0.588.
- Visual check of the final sheet (pairs across splits):
  - band 1 (the 24 highest crop scores, all at 14-32 bits, so never candidates): 3 the same
    scene (#1, r = 0.893, 19 bits, identical frames; #4, r = 0.837, 14 bits, and #6,
    r = 0.833, 15 bits, the same polyp with the same instrument); 21 different (similar wall
    texture; some training images recur). Likely cause: Kvasir-VQA mixes HyperKvasir and
    Kvasir-Instrument, so the same frame may exist at another size or crop, and its dHash
    changes.
  - band 2 (the 24 closest by dHash, 1-2 bits, crop 0.20-0.59): about 5 likely the same scene
    (#1, #8, #9, #10, #11), about 5 unsure, the rest different;
  - band 3 (within 4 bits, not joined, crop 0.50-0.64): about 9 of 12 the same scene (#1, #2,
    #3, #4, #7, #9, #10, #11, #12). The crop correlation under-scores true copies when the
    mucosa is smooth or slightly blurred, or when the highlights move (the blur subtraction
    amplifies them).
- Conclusion: both measures miss true duplicates; the split is not clean. Hence D02 amendment
  3 (embeddings, a rule chosen on human labels).

### Run 4 (reported 2026-10-28, Soheil, Kaggle, commit 5e08c51): rule full:0.93; NOT accepted

- Run by / date: reported 2026-10-28 by Soheil (`results/data/summary.csv` committed in
  629cb6d)
- Commit actually used: 5e08c51 (it holds the chosen rule in
  `results/data/near_duplicate_labels.csv`)
- The rule: `full:0.93`, chosen on amendment 4's both-raters truth
  (`near_duplicates:rule:*`: view 1, threshold 0.93, no crop part)
- RC-D1-embed's dataset attached: `rc-d1-embed`, with its 30 labelling sheets rebuilt from the
  `pairs_*.png` files under `/kaggle/input`
- Hardware / library versions, wall time: not reported here
- The automatic checks, all passed (from the committed `summary.csv`):
  - groups 4,443, the largest 370 (5.7 %);
  - held-out images with a confirmed duplicate in train: 0;
  - pairs within 4 bits not joined: 1,038 (365 across splits);
  - joined pairs 26,273;
  - strict test subset 706 images (74.9 % of the test images), 19,723 QA rows, margin 0.05.
- `split_sha256`: `4bc426fea4965a4a8408c6dffa7c9ad60be7b0f974d7eb624385db5e089de8d3`
- **The deciding check failed.** On `rc_d1_final_cross_split_pairs.png`, many cross-split
  pairs are the same scene (consecutive frames of one video). The reviewer counted, from a
  screenshot:
  - band 1 (the highest cosines): about 17 of 24;
  - band 2 (the highest crop correlations): about 4 of 24;
  - band 3 (the closest by the dHash): about 13 of 24.
- Likely cause (recorded as such): the primary truth required both raters to say
  `same_scene`. Rater 2's first written legend called the code "identical", a narrower notion
  than `same_scene`, so near-identical frames counted as negatives and pushed the threshold up.
- Verdict: **not accepted** (D02 amendment 5). Its split is not used. Its `summary.csv` stays
  committed until run 4b replaces it.
- Name of the private shared-data dataset: not reported here; do not attach it to any later
  card.

### The rule sweep (section 3c; reported 2026-10-28, Soheil, commit 8268bef): stopped

- Run by / date: reported 2026-10-28 by Soheil
- Commit actually used: 8268bef
- One line per rule, as reported:

  | Rule | Largest group | Guard (10 %) |
  |---|---|---|
  | full:0.92:or_crop:0.80 | 447 (6.9 %) | within |
  | full:0.90:or_crop:0.80 | 23.4 % | over: no sheet |
  | full:0.88:or_crop:0.80 | 41.6 % | over: no sheet |
  | full:0.86:or_crop:0.80 | 54.0 % | over: no sheet |
  | full:0.84:or_crop:0.80 | 70.8 % | over: no sheet |

  For `full:0.92:or_crop:0.80`: `split_sha256`
  `becacdaebcdee6424318785ed7e32ffc783ee6ce99817e5c7a2fe916d59fc245`; val/test confirmed
  duplicates 0; images train / val / test 4,513 / 968 / 968.
- Joined pairs, wall time, the either-rater rule line: not reported here.
- `results/data/near_duplicate_sweep.csv`: committed on 2026-10-28 (9d5e2e3); its counts agree
  with the lines above.
- The team's count of same-scene pairs (from the sheet):

  | Rule | Band 1 (cosine) | Band 2 (crop) | Band 3 (dHash) |
  |---|---|---|---|
  | full:0.92:or_crop:0.80 | about 12 of 24 | about 3 of 24 | about 1 of 24 |
  | full:0.90 to 0.84 | over the guard: no sheet | | |

- The selected rule: **none clean: stopped** (D02 amendment 5). D02 amendment 6 keeps the
  groups of `full:0.92:or_crop:0.80` and adds the held-out filter (section 3d).

### The held-out filter sweep (section 3d; reported 2026-10-28, Soheil): none clean; F = 0.86 (D02 amendment 7)

- Run by / date: reported 2026-10-28 by Soheil
- Commit actually used, wall time, the printed lines: not reported here
- `results/data/near_duplicate_filter_sweep.csv`: committed on 2026-10-28 (7222174). The
  unfiltered split there is 968 / 968 validation / test images (30,852 / 21,728 QA rows).
- The team's count of same-scene pairs (from the sheets) and the test kept (from the file):

  | F | Band 1 (cosine) | Band 2 (crop) | Band 3 (dHash) | Test kept (floor 50 %) |
  |---|---|---|---|---|
  | 0.90 | about 3 of 24 | 0 | 0 | 857 of 968 (88.5 %), met |
  | 0.88 | about 5-7 of 24 | 0 | 0 | 693 (71.6 %), met |
  | 0.86 | about 4-6 of 24 | 0 | 0 | 512 (52.9 %), met |
  | 0.84 | not judged | | | 336 (34.7 %), below |
  | 0.82 | not judged | | | 201 (20.8 %), below |
  | 0.80 | not judged | | | 113 (11.7 %), below |

- The remaining pairs are frames of the same examination with the camera moved, not copies
  (the team's reading).
- The selected F: **none qualifies** under amendment 6. **D02 amendment 7** (post hoc, before
  any model result) sets F = 0.86, the lowest F that meets the floor. At F = 0.86:
  - the test keeps 512 images and 12,067 QA rows, and 86 of its 147 masked images;
  - validation keeps 390 images and 11,598 QA rows;
  - 39 validation/test pairs meet a condition (not filtered).

  The internal test is reported as a "reduced-leakage" test with these residual counts.

### Run 4b (section 3e; reported 2026-10-29, Soheil): rule full:0.92:or_crop:0.80, F 0.86; ACCEPTED

- Run by / date: Soheil, reported 2026-10-29 (saved notebook version `notebookd7588ea09b`)
- Commit actually used, wall time: not reported here
- The rule and the filter: `--rule full:0.92:or_crop:0.80 --heldout-filter 0.86`
- The groups: 4,122 groups, the largest 447 (6.9 %). Held-out images with a confirmed
  duplicate in train: 0. Pairs within 4 bits not joined: 743 (111 across splits).
- The held-out filter at F 0.86:
  - validation keeps 390 of 968 images (11,598 QA rows);
  - test keeps 512 of 968 images (12,067 QA rows);
  - masked test images kept 58.5 %.
- Samples per split: train 106,627 / val 11,598 / test 12,067.
- The strict test subset: 512 images, the whole filtered test, so it is no longer a separate
  analysis (D02 amendment 7, additions of 2026-10-29).
- Hashes:
  - `split_sha256` `54dfa70a9aa99ea86262447acfd16fe4d4e871272781a31f39c9f330f4f7d090`, the same
    as the filter sweep's at F 0.86. It is pinned in `configs/data/kvasir_vqa_x1.yaml`;
  - `test_unfiltered_sha256`
    `adf50c68ee84f727329860ddbd17a6747d3b2e0e37e9e33dd4dcd6b36dc036cb`;
  - manifests: `kvasir_vqa_x1`
    `972ebfeb0176a05be4c6c8457a055b916b8eddceaf23c514fcd685ec1bcbacc5`, `kvasir_seg`
    `718bd4f5644714a771c04a130829b65553a483c34c3b810991225d275c2e32b3`;
  - the bundle: 8,511 files, `verify` OK, `tests/test_results.py` passed.
- The final contact sheet: it is the F 0.86 sheet of the filter sweep (the same split hash),
  judged under D02 amendment 7: about 4-6 same-examination pairs of 24 in band 1, none in
  bands 2 and 3.
- The private shared-data dataset: `medcompress-data` (made from that version's
  `medcompress_data` folder), shared with Amir and Farzan.
- `results/data/summary.csv`: committed by Soheil (38a20dc); its counts agree with the lines
  above.
- Anything unusual: none reported.
