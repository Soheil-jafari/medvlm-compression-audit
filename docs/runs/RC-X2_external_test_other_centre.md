# Run card RC-X2: external test set from another centre (PolypGen first), part A: licence, centres, masks and overlap

## 1. What and why

- Stage: S11 (D02 amendment 7 of 2026-10-28; PolypGen first by the amendment of 2026-10-31,
  `docs/preregistration.md` section 11, before any model result)
- Experiments: none. This part checks PolypGen before any model sees it.
- Purpose:
  - the internal test is a reduced-leakage test: same-examination pairs remain across splits,
    and they cannot be removed without patient or video ids (D02 amendment 7);
  - so an **external test set from another centre is co-primary**. Every model is scored on
    three tests (the filtered test, the unfiltered test and this external test), and the
    conclusions are reported for each;
  - **PolypGen first**: it has polyp masks and many polyps, so it carries both primary
    endpoints, and its small-polyp stratum also gets enough cases. GastroVision is not
    planned now (it has no masks of our mask findings as far as the agent knows, and may share
    a hospital with HyperKvasir; both unverified);
  - before the agent writes a loader, the team confirms that we may use PolypGen, that its
    images come from other centres than our Kvasir images, what its masks hold, and how many
    of its images are near-copies of ours.
- Who: **Amir** (the download and the two CPU steps; 2026-11-08). Steps 1 to 3 are under way
  (2026-12-17); the download cell is section 3b, the cells after it section 3c.
- **Permission received (2026-12-20; replaces the hold of 2026-12-18).** The release's
  corresponding author allowed the download and processing in private Kaggle sessions, a private
  copy on Kaggle visible only to Soheil and Amir, and publishing our results and non-image
  metadata (Soheil's record, section 6). Section 3d is not used. The method and every registered
  rule are unchanged. The cells of sections 3b and 3c are brought up to date (2026-12-20): the
  release is saved as the private dataset `polypgen-raw`, Amir's, shared with Soheil only, and
  every PolypGen save sets that share list on its own line; `save_dataset.py` refuses any other.
- Status: `done` (2026-12-22: the download, the freeze and the vision scan ran; section 6, runs (3)
  to (6), with the cell as run). **The scoring (RC-X2S) is decided: go, 2026-12-22**
  (section 6). Before: blocked until the download (2026-11-08; after it, the fp16 vision scan of the second amendment of 2026-11-13: images non-finite for the student or the teacher are dropped for every arm before any test evaluation): the licence is recorded from the paper
  (Ali et al., Sci Data 2023: **CC BY 4.0**, research use allowed, citation and acknowledgement
  required; the paper's commercial-use wording is inconsistent, irrelevant for academic use).
  **The Synapse page is stricter (read 2026-12-17: no redistribution, not on Kaggle, three papers to
  cite; section 3b)**; Amir records its wording. The loader and the overlap check are written (`src/medcompress/data/polypgen.py`,
  `scripts/polypgen.py describe` and `overlap`), to be run before any download is used. Centre
  C4 is Oslo: its counts are reported apart, and the external test without C4 is a
  sensitivity analysis. The bootstrap clusters by video sequence, not by frame. The small-polyp
  threshold is our training q1, unchanged. Part B's code is written (2026-12-13, synthetic
  tests): the frozen set (`scripts/polypgen.py freeze`), the `external_test` split in the
  evaluation, its comparisons (with and without C4) and the per-test verdicts.
- Part B (the frozen set, the scoring of the 28 saved models and the comparisons on it) is the
  card RC-X2S (`docs/runs/RC-X2S_external_test_scoring.md`); its choices are recorded in
  `docs/decisions/polypgen_part_b_2026-12-13.md`. The freeze and the vision scan run after this
  part's steps; RC-X2S stays `blocked` until they are committed.

## 2. Requirements

- **The licence first** (section 3, step 1). Download nothing until it is recorded.
- RC-D1 run 4b done (2026-10-29): the overlap is counted against its splits
  (`medcompress-data`).
- No GPU: a Kaggle CPU notebook, or any machine where you may store the data under your own
  access.
- Runtime: minutes for the overlap count (RC-X1's estimate; each image is fingerprinted once).
  Not measured for PolypGen.

## 3. Steps

Write every answer in section 6. Use numbers and field names only: no images, no patient
identifiers, no per-image rows, no file names.

1. **Licence.** Find PolypGen's official release from its paper (the paper's own link, not a
   mirror). Record:
   - the exact URL you opened, and its version or date;
   - the **exact licence name** as the release states it (for example the full name of a
     Creative Commons licence and its version), and where it is stated;
   - whether research use, use together with other datasets, and publishing results are
     allowed, and any condition (registration, a data-use agreement, citation, no
     redistribution, non-commercial use).

   The agent does not know the licence and cannot check it from here. **If the licence is not
   stated, or any of these is not allowed or not clear: stop**, and tell the agent through the
   inbox.
2. **The centres.** Record the hospitals or centres PolypGen's images come from, as its paper
   or release states, with the number of images from each. Also record where our images come
   from: Kvasir-VQA-x1 uses the images of Kvasir-VQA, from HyperKvasir and Kvasir-Instrument
   (D02); record the hospital(s) their papers name.

   The agent's recollection, **not verified from here**: one PolypGen centre is in Norway
   (Oslo University Hospital), and HyperKvasir comes from Bærum Hospital (Vestre Viken Health
   Trust, Norway). Check whether any PolypGen centre is a source of Kvasir. If one is, record
   which; its images are left out of the external test (or the team decides otherwise, before
   part B).
3. **Annotations** (counts and field names only):
   - the number of images: single frames, and frames from video sequences (separately);
   - whether patient, video or sequence ids exist, and per centre;
   - **polyp masks**: how many images have a mask with a polyp, and how many have an empty
     mask or are released as frames without a polyp (the **negatives**: the probes need absent
     polyps too);
   - whether one mask can hold several polyps, and the mask format (one binary image per
     frame, or something else);
   - any other labels (classes and counts).
4. **Download** with your own access, only if steps 1 and 2 passed: the cell of section 3b
   (2026-12-17). It also runs step 5. Since the permission of 2026-12-20 it saves the release as
   Amir's private dataset `polypgen-raw`, shared with Soheil only; the zip holds counts only.
5. **Overlap** against our splits (counts only). **Section 3b's cell runs it** on an images-only
   folder: the command below reads every image file under `IMAGES`, the masks included, so it
   needs a folder of images alone. Kept for the record:

```bash
git clone -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit && git log -1 --format=%H        # write this in section 6
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone,
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints  # so removing the clone keeps
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache              # every output
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
DATA=$(python scripts/find_inputs.py data) || exit 1         # found by its manifest
IMAGES=/kaggle/input/datasets/<user>/<polypgen-dataset>/<images-folder>   # PolypGen has no manifest: give its folder
python scripts/prepare_data.py overlap --data-root $DATA --images $IMAGES --name polypgen \
    --dedup-threshold 4
```

   This writes `results/data/polypgen_overlap.csv` (counts only): how many PolypGen images lie
   within 4 dHash bits of an image of each of our splits. Images of another centre should show
   none; a large count suggests shared sources. This is the first, cheap count; the full check
   of section 7 is part B.

## 3b. The download cell (2026-12-17; steps 4 and 5)

**The entity (2026-12-17, public Synapse metadata; nothing downloaded).** The paper's Data Records
section names `syn45200214`. It is **one file**, `PolypGen2021_MultiCenterData_v3.zip`, version 1
(2022-11-16), so it is the v3 archive; `syn26376615` is the project that holds it (the paper's DOI)
and an older v2. The cell checks this again (file entity, that name) before it downloads, and stops
saying what it found if not. Synapse lists no access requirement for it (level OPEN); an account and
its token are still needed. `release.json` records the Synapse id, version, file name, size and MD5
with the counts; it is committed as `results/data/polypgen_release.json`.

**Superseded by the permission of 2026-12-20 (section 6):** the release is saved as the private
dataset `polypgen-raw`, Amir's, shared with Soheil only. The paragraph, table and list below are kept
as they were weighed.

**The terms on the Synapse page differ from the paper's, so nothing is saved on Kaggle.** Read
2026-12-17 without an account (the project's wiki, last modified 2026-05-16; SHA-256 of its text
`b3c308dd09b9121a1eae62b1711d1d8740f7866a6a9fb5e4d61fdfadf9b8e8bb`):

| | The paper | The Synapse page |
|---|---|---|
| Licence | CC BY 4.0 | no licence name; its own "usage rules" |
| Redistribution | allowed by CC BY with credit | not allowed; **posting the data on Kaggle is named as not allowed** |
| Derived sets | allowed by CC BY | no new dataset may be created from it or redistributed |
| Citation | the Sci Data paper | **three** papers: Ali et al. Sci Data 10, 75 (2023); Ali et al. Sci Rep 14, 2032 (2024); Ali et al. Med Image Anal 2021, 102002 |
| Companies | - | a form first (does not apply to academic use; the team confirms) |

The research lead's rule of 2026-12-17 is that the page wins where the two differ, so the `SAVE_ANYWAY=yes`
and the sharing agreed the same day are **not** applied: the cell has no save step. Whether a *private*
Kaggle dataset shared between the authors counts is **not decided here**: it is a question for the
release's lead contact (named on the page). Until it is answered:

- every session that reads PolypGen would download it itself into `/kaggle/temp` with
  `polypgen_download.py`, and so needs its account's own Synapse account and Secret: the freeze, the
  vision scan, and each scoring session of RC-X2S (28 models). The cells of section 3c still read a
  `polypgen-raw` dataset and are **on hold** until the answer;
- `polypgen-external-set` (file names, labels and areas; no image) is a question for the same mail
  ("no new dataset").

**A centre for each sequence.** The design needs a centre for every image (the strata of the subset's
draw, the analysis without C4, the counts per centre). The single frames have one in their folder
(`data_C1` to `data_C6`); the sequences do not (`sequenceData/positive/seq1` to `seq23`,
`sequenceData/negativeOnly/seq1_neg` to `seq23_neg`). What was found before the download:

- the Synapse page, its annotations and the authors' benchmark README give no map;
- the paper's Figure 7 does, in part: the text says its colours give each sequence's centre. Read from
  the pixels of arXiv 2106.04463v3: all 23 negative sequences (C4: 1, 2, 3, 8, 9, 10; C1: 4 to 7; C5:
  11 to 13; C6: 14 to 23) and **11 of the 23 positive ones** (C4: 1, 2, 3, 6, 10; C5: 5; C3: 11; C2:
  12, 13; C6: 16, 23). Not shown: 4, 7, 8, 9, 14, 15, 17 to 22;
- it does not agree with the rest of the paper everywhere: `seq11` has C3's colour, while the paper's
  counts give C3 single frames only (its 457 positives are the 457 accepted single frames). The
  published version's figure (Sci Data 10, 75) was not compared with this preprint's;
- the release has two places that may hold more: `data_C6/dataDetails_EndoCV2021_csv` and
  `imagesAll_positive` (copies whose names may carry the centre).

After the download the cell searches the paths, the names of the copies and the documents, and prints
counts only: sequences tied to one centre or to several, lines with a sequence and a centre, the
column names of a CSV, the frames per sequence. It also adds up the frames per centre by Figure 7's
colours against the paper's totals (negative: C1 223, C4 1,566, C5 731, C6 1,755; positive sequence
frames: C1 228, C2 865, C3 0, C4 450, C5 250, C6 432). Nothing in the loader uses that figure.

**Decided by the amendment of 2026-12-18 (pre-registration section 10), before any download:** the
authors' map if they give one, else option C; not B, not D. The table is kept as it was weighed.

**The options if the release has no map** (the research lead chooses; the choice is an amendment
dated before the freeze):

| Option | Cost |
|---|---|
| A. Ask the authors for the map (one mail, with the Kaggle question) | waiting time; nothing is lost |
| B. Figure 7's colours, for the sequences it shows, if its frame totals match the paper's | a map read from a figure with one known contradiction; 12 positive sequences stay without a centre and need A, C or D |
| C. Sequences without a centre only in the overall analysis; single frames for anything per centre | by the paper **every negative frame is a sequence frame**: the analysis without C4 and the counts per centre would have positives only, so no specificity, balanced accuracy or AUROC there; the subset's draw puts those images in a stratum of unknown centre; Oslo's sequences stay in the overall analysis |
| D. The sequences dropped | 1,537 of 8,037 images left, **with no negative frame by the paper**: only sensitivity and small-finding recall could be computed on PolypGen at all |

**`seq1` and `seq1_neg`.** **Replaced by the amendment of 2026-12-18, item 4:** each sequence folder
is its own cluster, and two folders are joined only where the authors say they hold one video. The
reasoning below is what was weighed. (Until then the loader gave both one bootstrap cluster when no
centre separated them, a recorded note, not a stop; research lead, 2026-12-17.) Neither the page nor the paper says they are one video; the
paper takes the negative sequences from videos without polyps, or from areas away from a polyp, and
**Figure 7 gives five of the shared numbers (5, 6, 11, 12, 13) different centres**, so the number does
not link them. Joining unrelated videos has no error in it that favours a result, but it lowers the
number of clusters (46 sequences would become 23) without a reason; one cluster per folder is the exact reading of the
registered "video sequence". The key also
depends on the centres: without them all 23 pairs are joined, with them only the pairs of one centre.
So the same amendment has to settle the key.

**The layout.** The page also prints the release's folder tree. The loader
(`src/medcompress/data/polypgen.py`) fits it as written there:

| The loader needs | The page's tree |
|---|---|
| a centre token in the path of a single frame | `data_C1` to `data_C6` |
| `images*` beside `masks*` | `images_C1` / `masks_C1`, `images_seq1` / `masks_seq1` |
| frames without a polyp under `negative*` | `sequenceData/negativeOnly/seq1_neg` |
| no other folder of images | **two kinds of copies**: `bbox_image_*` (boxes drawn in) and `imagesAll_positive`. The loader now leaves them out; they have no masks, so they could never enter the frozen set. The cell counts them and stops if a file of `imagesAll_positive` is not byte for byte an image found elsewhere |

Whether the archive matches its page is checked by the cell (exit 6 with the differences if not).

**Ready to run (2026-12-20; permission in section 6).** The cell downloads the release into
`/kaggle/temp`, checks and counts it as before, and saves it as the private dataset `polypgen-raw`.
**Run it exactly as it stands here** (research lead, 2026-12-20): no cell is changed or patched on
Kaggle. If it fails, send its lines and wait. The cell's code is unchanged since the second run;
what `layout` and `describe` do changed (section 6, the second run's decisions).

**Set-up.**

| | |
|---|---|
| Account | **Amir** (`stamir`): the dataset is his. Never account 3 |
| Notebook | **private** (never shared or made public; Kaggle keeps `/kaggle/working` with each version, and it holds counts only) |
| Machine | CPU (Accelerator: None), Internet on |
| Inputs (Add Input) | `medcompress-data` only (the overlap) |
| Kaggle Secrets attached | `SYNAPSE_AUTH_TOKEN` (View and Download scopes; the new token), `KAGGLE_USERNAME` and `KAGGLE_KEY` (the save). `MEDCOMPRESS_SHARE_WITH` may stay attached: the cell sets `MEDCOMPRESS_SHARE_WITH=soheiljafarifard` on its own line, which wins over the Secret, and `save_dataset.py` refuses any other list for PolypGen |
| Disk | `/kaggle/temp` must hold 2.2 times the archive plus 1 GiB: 8.60 GB (the download script checks it and stops if short). The peak is now the extracted release and the save's staging copy together (about 2 x the archive) |
| Time | the download took about a minute on the first run (2026-12-20, section 6); minutes for the extraction and the counts, then the upload of about 3.4 GB and Kaggle's processing (never timed for a dataset this size) |

The Synapse token is read from Kaggle Secrets only, and never printed or written: it is never typed in
a cell. **First** sign in on https://www.synapse.org/Synapse:syn26376615 and record the page's wording
in section 6. The release lives in `/kaggle/temp` (Kaggle does not keep it with the notebook) and in
the private dataset; `/kaggle/working` gets the counts zip only.

```bash
%%bash
set -o pipefail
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
OUT=/kaggle/working/rcx2a; TMP=/kaggle/temp; RAW=$TMP/polypgen-raw; LINKS=$TMP/polypgen-links
rm -rf "$OUT" "$RAW" "$LINKS" "$TMP/save_dataset" /kaggle/working/results_RCX2A.zip; mkdir -p "$OUT" "$TMP"
hide() { sed -uE "s#[^ '\"/*]+\.(jpe?g|png|tiff?|bmp|txt|csv|xml)#<file>#gI"; }   # no file name in the output or the zip
run() { "$@" 2>&1 | hide | tee -a "$OUT/log.txt"; }
finish() {        # always leaves results_RCX2A.zip (counts only)
  cp results/data/polypgen_describe.csv results/data/polypgen_overlap.csv "$OUT/" 2>/dev/null
  git log -1 --format=%H > "$OUT/commit.txt"
  python -c "import shutil; shutil.make_archive('/kaggle/working/results_RCX2A', 'zip', '/kaggle/working', 'rcx2a')"
  echo "exit code: $1"; ls -l /kaggle/working/results_RCX2A.zip; exit $1
}
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six                               # the save (scripts/save_dataset.py)
pip install -q --target "$TMP/synapse_pkgs" "synapseclient==4.15.0" \
  || { echo "STOP: synapseclient was not installed"; finish 1; }  # its own folder: no other package changes
DATA=$(python scripts/find_inputs.py data) || finish 1
# 1-3: login, entity (syn45200214, version, size, MD5), access, disk, download, counts
run env PYTHONPATH="$TMP/synapse_pkgs" python scripts/polypgen_download.py --out "$RAW" \
  --summary "$OUT/release.json" || finish 5
# 4: the layout against the loader's rules, and where a sequence's centre could be read
run python scripts/polypgen.py layout --root "$RAW" --link-images "$LINKS"; CODE=$?
[ "$CODE" = 0 ] || finish $CODE   # the layout differs: nothing is saved
# 5: the counts, and the dHash overlap on the images alone
run python scripts/polypgen.py describe --root "$RAW" || CODE=1
run python scripts/prepare_data.py overlap --data-root "$DATA" --images "$LINKS" --name polypgen \
  --dedup-threshold 4 || CODE=1
# 6: the release as the private dataset polypgen-raw (Amir's), shared with Soheil only (section 6)
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard
run python scripts/save_dataset.py --name polypgen-raw --src "$RAW" --staging "$TMP/save_dataset" || CODE=7
finish $CODE
```

**Expected lines, in order:** `access: level ...`, `release: syn45200214, version 1, PolypGen2021_MultiCenterData_v3.zip, 3419253506 bytes, MD5 ...`, `disk: ...`, `downloaded ... size and MD5 match Synapse's`, `inner archive <name>: <bytes> bytes, CRC-32 <hex> (the outer archive's listing)` (printed before any extraction), the files per top folder of the inner archive (on v3, the concatenated copies; the release itself is the outer archive's other files), `inner archive <name>: <n> files extracted into <folder>, then deleted`, `<k> other file(s) of the outer archive, kept in <folder>`, `DOWNLOAD OK`; the layout's counts, among them `note: <n> files are second copies (concatenated): not read as images`, `concatenated copies: 3762 previews verified against the pinned v3 extraction ...` (since `038b210`; on another release `<n> of <n> concatenated copies pass ...`, and any copy that fails stops the layout with the same counts), `note: 1 of <n> images (at most 0.5 %) have no exactly matching mask ...` and `note: 1 mask files are matched to no image: counted` (as the second run read the release), and under `centres the release gives` the sequences that get a centre, the sources, the conflicts and the frames per centre (sequence names and counts only), then `centres: release-internal` or `centres: no map`, and `LAYOUT OK` (sequences without a centre are printed as `CENTRE UNKNOWN`, a recorded state since the amendment of 2026-12-18, not a stop); the `polypgen:` counts of `describe` (with `polypgen:orphan_masks` and `polypgen:non_images_in_mask_folders`, and the line `files that are no image in mask folders: <n>, in <folders>`) and of `overlap`, each ending `wrote ...`; `PolypGen data: share list soheiljafarifard (allowed)`; `DATASET OK stamir/polypgen-raw (<n> files, names and sizes match the source)`; `SHARE OK shared (read) with soheiljafarifard`; `exit code: 0`.

**Send** `results_RCX2A.zip` and the printed output. The zip holds `log.txt`, `release.json` (the
archive's Synapse id, version, file name, size and MD5; the inner archive's name, size, CRC-32 and
file count; the count and folders of the outer archive's other files; files per top-level folder), `commit.txt` and
the two count files. **May be printed:** counts, folder patterns, the archives' own names (outer and inner), sequence
folder names (`seqN`), the dataset's name. Never an image, a file name inside the release or a
per-image row (the `hide` filter also replaces any such name in the log). Exit codes: 0 everything ran
and the dataset is saved; 5 access, entity, disk or download (nothing saved); 6 the layout differs, or
the authors' map does not fit it (the list says how; nothing saved); 1 `describe` or `overlap` failed
(the release is still saved if `DATASET OK` is printed); 7 the save failed (`DATASET ERROR` says why;
a refusal of the share list saves nothing). Before a rerun after exit 7, look at Amir's datasets on
Kaggle: if `polypgen-raw` exists (the save stopped after Kaggle created it), delete it first, or
the rerun downloads again and stops on "already exists". With the authors' map, add `--centre-map <its file>` to
`layout`.

## 3c. The cells after it, in order

**Ready once `polypgen-raw` is saved (2026-12-20).** Both cells read `polypgen-raw` (section 3b).
**The freeze no longer waits on the centres' rule:** the research lead answered the code's choices
(c) and (d) on 2026-12-20 (a centre only from an exact uppercase token `C1` to `C6` set off by `_`,
`-`, `.`, `/` or a name's ends; a document line with exactly one sequence and one centre), recorded
under the amendment of 2026-12-18 before the freeze. The centres are settled (amendment of 2026-12-18; its reading of
2026-12-20): `layout` does not stop on sequences without a centre, and `freeze` records them (`polypgen_external.json`, `centres`: the branch, the map's source
and SHA-256, the images and clusters of unknown centre). With the authors' map, `layout`, `overlap` and
`freeze` take `--centre-map <its file>`. **Order:** download (3b), freeze (cell 1), **stop** (the
small-polyp count, overall and without C4: counts only), the team decides, the vision scan (cell 2),
then the scoring (RC-X2S).

| # | What | Account | Inputs | Time (estimates) | Starts when |
|---|---|---|---|---|---|
| 1 | The held-out filter (`overlap`) and the **freeze** (cell below) | Amir, CPU | `medcompress-data`, `polypgen-raw` | about 1 to 2 h: DINOv2 embeddings of 4,513 training and about 8,000 PolypGen images on a CPU (RC-D1-embed planned 20 to 50 min for 6,449 images on a CPU, never tested); the save of the frozen list takes minutes | the research lead has read `results_RCX2A.zip` and section 6 |
| - | **Stop.** The number of small polyps in the frozen set, overall and without C4, is reported (counts only), and the team decides whether the external test is worth about 45 GPU h | - | - | - | - |
| 2 | The fp16 vision scan, student then teacher, and the drop list (cell below) | Amir, one T4 | `medcompress-data`, `polypgen-raw`, `polypgen-external-set` | under 1 h (the internal scan's time was not recorded) | the freeze's three files are committed and the team said go |
| 3 | RC-X2S | Soheil or Amir (never account 3) | - | - | blocked; its session page follows the freeze (RC-X2S section 2c) |

**Cell 1: the filter and the freeze.**

| | |
|---|---|
| Account | **Amir** (`stamir`): `polypgen-external-set` is his. Never account 3 |
| Notebook | **private** (never shared or made public) |
| Machine | CPU (Accelerator: None), Internet on |
| Inputs | `medcompress-data`, `polypgen-raw` |
| Kaggle Secrets attached | `KAGGLE_USERNAME`, `KAGGLE_KEY` (the save). The share list is set in the cell, on its own line |
| Time | about 1 to 2 h (estimate above) |


```bash
%%bash
set -o pipefail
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
pip install -q -r requirements/base.txt -r requirements/train.txt && pip install -q -e . --no-deps
pip install -q "kaggle==2.2.5" six
OUT=/kaggle/working/rcx2_freeze; SET=/kaggle/temp/polypgen-external-set
rm -rf "$OUT" "$SET"; mkdir -p "$OUT" "$SET"
DATA=$(python scripts/find_inputs.py data) || exit 1
RAW=$(find /kaggle/input -type d -name polypgen-raw | awk '{print length($0), $0}' | sort -n | tail -1 | cut -d' ' -f2-)
[ -n "$RAW" ] || { echo "STOP: polypgen-raw is not attached"; exit 1; }   # the innermost folder of that name
python scripts/polypgen.py layout --root "$RAW" | tail -1 | grep "LAYOUT OK" || { echo "STOP: the layout differs"; exit 6; }
python scripts/polypgen.py overlap --root "$RAW" --data-root "$DATA" --private-dir "$SET" || exit 1
python scripts/polypgen.py freeze --root "$RAW" --private-dir "$SET" || exit 1
cp results/data/polypgen_heldout_filter.csv results/data/polypgen_external.csv results/data/polypgen_external.json "$OUT/"
python -c "import shutil; shutil.make_archive('/kaggle/working/results_RCX2_freeze', 'zip', '/kaggle/working', 'rcx2_freeze')"
export MEDCOMPRESS_SHARE_WITH=soheiljafarifard   # PolypGen: Soheil only (section 6); save_dataset.py refuses any other list
python scripts/save_dataset.py --name polypgen-external-set --src "$SET" 2>&1 \
  | sed -uE "s#[^ '\"/*]+\.(jpe?g|png|tiff?|bmp)#<file>#gI" || { echo "STOP: polypgen-external-set is not saved"; exit 7; }
grep -E "polypgen_external:(images|positives|negatives|small_positives|clusters)(:without_C4|:C4|:unknown)?," "$OUT/polypgen_external.csv"
echo "STOP HERE: send results_RCX2_freeze.zip; no vision scan or scoring cell runs before the team's decision"
```

**Expected lines:** `LAYOUT OK`; the `polypgen:heldout_*` counts and `wrote ...` of `overlap`; the
`polypgen_external:` counts, `left out without a mask: <n> images (hashed ids in the record), <m> masks
matched to no image` and `froze <n> images ...` of `freeze` (and `CENTRE UNKNOWN (recorded in the
record)` for the sequences the release gives no centre); `PolypGen data: share list soheiljafarifard (allowed)`; `DATASET OK
stamir/polypgen-external-set (<n> files, names and sizes match the source; `external_test.csv` and `polypgen_removed.json` among them)`; `SHARE OK shared (read)
with soheiljafarifard`; the count lines (images, positives, negatives, small positives, clusters):
overall, `:without_C4` (C4 **and the images of unknown centre** left out, as the sensitivity
analysis does; without the authors' map, every sequence the release gives no centre, or whose
sources conflict), `:C4` and `:unknown` (no `:unknown` line if every image has a centre); `STOP HERE`. **Send** `results_RCX2_freeze.zip`: `polypgen_heldout_filter.csv`,
`polypgen_external.csv` (counts) and `polypgen_external.json` (digest, size; the centres, with the release's centre per sequence, its
conflicts and each source's digest; the image left out without a mask by hashed id; no file name).
**May be printed:** counts and sequence folder names only. `external_test.csv` and
`polypgen_removed.json` hold file names: they stay in `/kaggle/temp` and the private dataset, never in
the zip or the output. Exit: 0 done; 6 the layout differs; 7 the save failed; 1 another step.

**Cell 2: the vision scan** (after cell 1's files are committed and the team said go).

| | |
|---|---|
| Account | **Amir** (`stamir`). Never account 3 |
| Notebook | **private** (never shared or made public) |
| Machine | GPU T4 x1 is enough (one T4 is used), Internet on (the base models) |
| Inputs | `medcompress-data`, `polypgen-raw`, `polypgen-external-set` |
| Kaggle Secrets | none needed: the cell saves no dataset |
| Time | under 1 h (an estimate; the internal scan's time was not recorded) |


```bash
%%bash
set -o pipefail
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
OUT=/kaggle/working/rcx2_scan; SCAN=/kaggle/temp/rcx2_scan; rm -rf "$OUT" "$SCAN"; mkdir -p "$OUT" "$SCAN"
RAW=$(find /kaggle/input -type d -name polypgen-raw | awk '{print length($0), $0}' | sort -n | tail -1 | cut -d' ' -f2-)
SET=$(dirname "$(find /kaggle/input -name external_test.csv | head -1)")
[ -n "$RAW" ] && [ -f "$SET/external_test.csv" ] || { echo "STOP: polypgen-raw or polypgen-external-set is not attached"; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
for M in student teacher; do   # the per-model scans stay in /kaggle/temp; ids are not printed
  python scripts/scan_vision_finite.py --model $M --external "$SET" --external-images "$RAW" --out "$SCAN" 2>&1 \
    | sed -uE 's/(non-finite value in fp16): \[.*\]$/\1 (hashed ids: in the committed list)/' || exit 1
done
python scripts/make_drop_list.py "$SCAN/vision_scan_student.csv" "$SCAN/vision_scan_teacher.csv" --external || exit 1
cp results/data/nonfinite_drop_external.csv "$OUT/"
python -c "import shutil; shutil.make_archive('/kaggle/working/results_RCX2_scan', 'zip', '/kaggle/working', 'rcx2_scan')"
echo "SCAN DONE"
```

**Expected lines:** per model, `student vision tower, external_test: <k> of <n> images give a
non-finite value in fp16 (hashed ids: in the committed list)` and `<n> images scanned in <m> min`;
then `external_test: <k> image(s) dropped for every arm`, `wrote results/data/nonfinite_drop_external.csv`,
`SCAN DONE`. **Send** `results_RCX2_scan.zip`: it holds `nonfinite_drop_external.csv` alone (hashed
ids, the list to commit; the research lead's yes of 2026-12-14). **It saves nothing else of PolypGen:**
no dataset (no save step, so no share list), the per-model scans in `/kaggle/temp`, the model weights
in `/kaggle/temp/hf`. **May be printed:** counts only.

**Tested here (2026-12-20):** the three cells' shell syntax (`bash -n`), that every PolypGen save in
this card and RC-X2S sets `MEDCOMPRESS_SHARE_WITH=soheiljafarifard` on its own line before it and
that no cell names account 3 (`tests/test_polypgen_cells.py`); the guard in `save_dataset.py` with a
fake Kaggle client and Amir's Secret as it is (`tests/test_kaggle_dataset.py`); the scripts each cell
calls (their own tests). Before 2026-12-20, the download cell from start to end on a synthetic release
with the published folder names and synthetic shared data, with a fake Synapse client. **Not tested here:** a logged-in download (the client's calls were tried without an account up to
the access check, on public metadata), the archive's real folders, and every time and disk figure.

## 3d. If the authors say no to any Kaggle use (written 2026-12-18; neither is chosen)

**Not used: permission received (2026-12-20).** Both options below are kept as they were weighed.

The choice is Soheil's and Amir's, when the answer comes (research lead, 2026-12-18).

| Option | What it takes | Cost |
|---|---|---|
| 1. A rented GPU for every PolypGen step (**not used: permission received (2026-12-20)**) | the download, the freeze and the vision scan, the 28 scoring sessions and the comparisons on a machine outside Kaggle; RC-T1 rents one already | **about 45 GPU h** (the estimate of section 3c, from T4 times); the GPU type is still open (`hardware.final_timing` is `TODO` in `configs/base.yaml`), so no price is recorded. The 28 models' hand-offs and the shared data have to be copied there from Kaggle (their size is not recorded here). `t` was measured on a T4 only, so the time per model there is not known, and the internal tests were scored on T4s: a different GPU for the external test is a deviation the paper states. Whether the authors' terms cover a rented machine is part of their answer |
| 2. PolypGen dropped, as a stated limitation (**not used: permission received (2026-12-20)**) | a dated amendment (section 10): the external test is co-primary (D02 amendment 7), so the verdicts would be the internal tests' alone, without the combined column | no GPU h. The internal test is a reduced-leakage test (same-examination pairs remain), the reason an external test was made co-primary; the paper states that no external test was run and why. Part B's code (the frozen set, the `external_test` split, its comparisons) stays unused; E5 activation B3's rerun model was saved for this test only |

## 4. What to paste back and commit

- Section 6, filled.
- Commit `results/data/polypgen_overlap.csv` if step 5 ran.
- Never commit the data, the images, file names or per-image rows.

## 5. Pass criteria

| Check | Pass if |
|---|---|
| Licence | the exact licence is recorded, and research use, use with other datasets and publishing results are allowed (step 1); otherwise stop |
| Another centre | no PolypGen centre is a source of Kvasir, or that centre's images can be left out (step 2) |
| Primary endpoints | polyp masks exist for enough images to give a small-polyp stratum (step 3; read with the agent, no number fixed in advance) |
| Negatives | frames without a polyp exist, so the probes have absent cases (step 3) |
| Overlap | counted; the agent reads it with the team before part B |

## 6. Run report (filled by the person who ran it)

- Mail to the release's lead contact (Amir; research lead, 2026-12-18). It asks about: a private
  Kaggle session that downloads at run time and saves nothing; a private dataset shared only among
  the authors; the sequence-to-centre map; whether `seqN` and `seqN_neg` are the same video;
  committing non-image metadata (file names, labels, mask areas). Its text is not recorded (it holds
  his address). Soheil wrote with the same questions on 2026-12-19. The answer is recorded below.

### PolypGen permission (Soheil's record, committed 2026-12-20)

**PolypGen permission (recorded by Soheil Jafari, 2026-12-20).**

On 2026-12-20, Dr Sharib Ali (University of Leeds, corresponding author of PolypGen) answered by
email the questions Soheil Jafari sent on 2026-12-19, following an earlier email from Amir. He
asked that his email not be shared beyond the authors, so its text is not recorded here. Soheil and
Amir keep the original.

In summary, he gave permission to:

1. download PolypGen and process it in private Kaggle sessions;
2. keep a private copy on Kaggle, visible only to Soheil and Amir;
3. publish our results, and non-image metadata derived from the release (file names, labels,
   mask areas).

He noted that PolypGen is a public dataset released to be used.

He did not answer the questions on which centre each sequence comes from, or on whether `seqN`
and `seqN_neg` are the same video.

*(One clause of the third sentence is reworded at Soheil's request, 2026-12-20; the rest is as he
wrote it.)*

### What the permission changes (research lead, 2026-12-20)

Nothing in the method or in any registered rule:

- **No centre map:** the fallback of the amendment of 2026-12-18 applies (sequences of unknown
  centre).
- **`seqN` and `seqN_neg`: different videos and different clusters.** Source: the data paper's
  Methods, as the research lead states it: positive sequences come from videos with a confirmed
  polyp, negative ones from patient videos with normal mucosa. This agrees with the amendment of
  2026-12-18, item 4 (each sequence folder its own cluster).
- **Metadata publishing is allowed, but the design does not change:** `external_test.csv` stays in
  the private dataset `polypgen-external-set`, and the repository keeps counts, digests and hashed
  ids, as planned.
- **Sharing:** Amir owns the PolypGen datasets; each is shared with `soheiljafarifard` only. Account
  3 (`alexbd79`) is not an author's and never gets PolypGen. The cells set the share list on their
  own line, and `save_dataset.py` refuses any other list for PolypGen data (2026-12-20, the commit
  after this record).

### Run note: the first download (Amir, 2026-12-20; the download step only)

Amir ran section 3b at `3c7b665` (notebook `stamir/mip-final1`, 2026-12-20 18:41). Its lines:

```
syn45200214: FileEntity PolypGen2021_MultiCenterData_v3.zip, version 1
access: level OPEN, conditions not yet accepted: False, may download: True
release: syn45200214, version 1, PolypGen2021_MultiCenterData_v3.zip, 3419253506 bytes, MD5 bd0c0b6d70a0c0b1a5a36f6a5a200205
disk: 2683.71 GB free in /kaggle/temp/polypgen_download; the archive is 3.42 GB; needed 8.60 GB
downloaded PolypGen2021_MultiCenterData_v3.zip (3.42 GB); size and MD5 match Synapse's
STOP: the archive holds 1 further archives, which would need a second extraction: tell the research lead
exit code: 5
```

Access, entity, size, MD5 and disk passed; the outer zip holds one further archive, so the script
stopped before extracting anything, and nothing was saved.

**The fix (research lead, 2026-12-20; `scripts/polypgen_download.py`, `extract()`).** Exactly one
inner archive, and only a `.zip`: the outer archive is extracted, then the inner zip, into the folder
it lies in, with the outer one's checks (an operating system's own files left out, no encryption,
the disk rule, no path leaving the folder, the file count matching the listing; new for both levels:
the explicit path check and a compression method Python's `zipfile` reads, Deflate64 for one being
unreadable; for the inner zip: it must be a readable zip, and no file of it may replace one of the
outer archive's), then the inner zip is deleted. The inner archive's name, size and CRC-32 are
printed from the outer listing before anything is extracted, and named in every stop. A third level (an archive inside the inner zip), two or more inner archives, or an inner one
that is no zip (`.tar`, `.gz`, `.7z`, `.rar`) stop. The outer archive's other files (a README, say)
stay where they lie, counted apart, with their folders printed; the files per top folder are counted
below the inner archive's own wrapping folders, and `layout` reads the release wherever it lies.
`release.json` records the inner archive's name, size and CRC-32 (from the outer listing) and its
file count; archive and folder names only, never an image's. No change to the method and no
amendment: the download step only. The cell is unchanged; Amir reruns it in a new private notebook.
Tests: `tests/test_polypgen_download.py` (one inner zip with a README, in two layouts; a third
level, two inner zips, an inner `.tar`, an escaping path and an unreadable compression method stop,
with no image where `layout` looks). Only Kaggle shows the inner archive's real name and wrapping
folder, what else the outer zip holds, and whether `layout` passes on it.

### Run note: the second download (Amir, 2026-12-20; the layout stopped, exit 6)

Amir reran section 3b. The cell was changed before it ran, by neither the research lead nor the
repository: it checked out `7f02738` detached, applied an inline `git apply` patch to
`src/medcompress/data/polypgen.py`, and added a diagnostic block. The patch read every file under
`PolypGen2021_MultiCenterData_Concatenated` as a second copy ("concatenated"), matched masks
ignoring case and spaces, left second copies out of the mask count, and checked that no two images
map to one mask. **It is not in the repository and is not adopted**; what is taken from it is
written anew, with tests, in the commit after this note. Nothing of this run is committed but its
counts, as the research lead gave them (counts and folder names only; nothing was saved):

```
inner archive .../PolypGen2021_MultiCenterData_Concatenated.zip: 748136035 bytes, CRC-32 ca19a873
3762 files below .../PolypGen2021_MultiCenterData_Concatenated: C1 256, C2 301, C3 457, C4 227, C5 208, C6 88, seq1..seq23 (2,225 in all)
23157 other files of the outer archive (the release's usual folders, codes/, dataDetails_PolypGen_SingleFrames/, 1 .html, 1 .md, 3 .txt)
files per folder pattern: data_C#/images_C# 1537, masks_C# 1537, bbox_C# .txt 1473, bbox_image_C# 1386 + bbox_images_C# 88,
  imagesAll_positive 3762, sequenceData/negativeOnly/seq#_neg 4275, positive/seq#/images 2225, masks 2225 .jpg + 184 .txt, bbox 2225
the loader reads 8037 images, 8036 labelled, 3761 with a mask, 1583 clusters
notes: 3699 drawn boxes, 3762 gathered, 3762 concatenated: not read as images
centre for each sequence, searched in the release: paths 11 of 46 sequences tied to one centre, 0 to several;
  names of the gathered copies 8 of 46, 0 to several; a .txt at the top (23,328 lines): 2,891 lines with a sequence and a centre
dataDetails_PolypGen_SingleFrames: 5 .csv (257/302/458/228/209 lines; columns fileList, sizeType, sizeVal, annotations)
frames per sequence: seq1 36 ... seq23 56; seq1_neg 315 ... seq23_neg 150 (positives 2,225, negatives 4,275)
STOP: 1 images have neither a mask nor a negative* folder; 3762 mask files, 3761 of them matched to an image
diagnostic: 1 unused mask in an annotation folder; the unmatched image is a single frame; one unused mask in the same group;
  dimensions agree; the stems differ (operations 'equal', 'replace')
exit code: 6
```

So the inner zip holds the concatenated copies, and the release itself is the outer archive's
other files. These counts were read with the unadopted patch, so they are not the repository's
reading.

**Decisions (research lead, 2026-12-20; before the freeze, no model scored on PolypGen):**

1. **The concatenated copies:** 3,762 files, one per positive image (1,537 single frames and 2,225
   sequence frames), as many as `imagesAll_positive`; very likely previews (image and mask side by
   side). Verified on Kaggle from counts only: for each, its original found by name, and its width
   a whole multiple (2 or more) of the original's at the same height. If all pass, they are second
   copies ("concatenated"); if any fail, `layout` stops with the counts. The check stays in
   `layout`.
2. **The image without a mask:** excluded by a general rule, not paired by a similar name (the
   reading of the freeze recorded in `docs/decisions/polypgen_part_b_2026-12-13.md`): the expected
   set is 8,036 images before the held-out filter.
3. **The 184 `.txt` files in mask folders:** not images; counted in `describe`, with the folders
   they lie in. No stop.
4. **Sequence centres from the release itself:** the reading of the amendment of 2026-12-18
   recorded in `docs/preregistration.md` (2026-12-20), before the freeze.
5. **Process:** Amir runs only cells taken from the repository. If a cell fails, he sends its lines
   and waits.

### Run note: the download, the freeze and the scan (Amir, 2026-12-22; runs (3) to (6))

From Amir's handoff of 2026-12-22; the counts are read from the committed files. The research lead
checked the three result zips (counts and schemas only), 2026-12-23.

| Run | What | Outcome |
|---|---|---|
| (3) | the release restored and packed, `layout`, `describe`, the dHash count | `results_RCX2A.zip`; the packed release saved as a private dataset |
| (4) | the held-out filter and the freeze | `results_RCX2_freeze.zip`; `stamir/polypgen-external-set` saved |
| (5) | the vision scan, first attempt | stopped before inference (exit 128): `polypgen_heldout_filter.csv` was not on the branch yet |
| (6) | the vision scan | passed after `c80c05f`; `results_RCX2_scan.zip`; about 1 h 42 min in all |

- **Code:** pinned at `038b210`. **Shared data:** commit `4038a6bb`, as the scan reported it.
- **Scan:** 6,323 images per encoder, about 26 min each. Non-finite in fp16: 19 images for the
  student, 0 for the teacher. The union, 19 images (0.30 %), is dropped from every arm, so
  **6,304 images** stay for every full-set pass.
- **The code commits `038b210` and `c80c05f` were pushed from Amir's account directly.** Content
  reviewed: `038b210` by the research lead of that day, `c80c05f` by the present research lead (the
  same rows as his zip).

**What `038b210` changed in `layout`.** On v3, 3,761 of the 3,762 concatenated copies have an exact
original but a width that is no whole multiple of it, and one copy has no exact original. By
decision 1 of the second run (above) that stops `layout`. Since `038b210` the copies pass instead when
they are exactly the files of the pinned v3 archive: the download step writes a receipt (a SHA-256
over their paths and contents) only for that archive (its id, version, size, MD5 and the inner
archive's size, CRC-32 and file count), and `layout` checks it. Any other release still meets the
whole-multiple rule. Confirmed by the research lead and recorded in `docs/preregistration.md` section 10
(note of 2026-12-23, under the amendment of 2026-12-18 on the centres). The copies are never read as images, so the frozen set's images and labels do
not depend on this check; they are one of the sources of a sequence's centre, through the 3,761
exact links only.

**The files (SHA-256).** "Git" is the committed file; "zip" is the file in Amir's zip.

| File in `results/data/` | Rows | Git | Zip |
|---|---|---|---|
| `polypgen_heldout_filter.csv` | 37 | `99d1bea9bf2f6475bc7b916d72898548392e917755466ae9c7761f25fb403a72` | `a02d9c94388b48e2a2994bf39a4640055de5481560efef80f6f76775cad0afc0` |
| `polypgen_external.csv` | 65 | `e9dc40072fe674a023ed3553dc9e4a03fb29688114a012a36c5b78205478004d` | `e3f8e45ca1de419f21cdaf1721d04de8b375622953dfb8bb371824f08e20d583` |
| `polypgen_external.json` | - | `e6cc1141b3732b7db4a121935039910c3239e475978f3e9065688a63dabdb14a` | the same |
| `nonfinite_drop_external.csv` | 19 | `aea5632906c47a96094759f91dc5c51b5d36b813df747d2d5653cef7fecc00c0` | the same |
| `polypgen_describe.csv` | 56 | `f4299ec775c33ebfb2b11c94c0248463536b849b522682543b26d53328405ac3` | the same |
| `polypgen_overlap.csv` | 6 | `5ddca227d43a09cbe1f436ef0d31741b1ae1051a692929827580b80b693dbf58` | the same |
| `polypgen_release.json` | - | `f8dafd153e6149e577684a566a1c17aa6eac6d0a1c204032d2ef33e9b1f22346` | the same (`release.json`) |

- The two freeze CSVs differ from the zip's **in line endings only** (LF in git, the writer's CRLF in
  the zip); the rows and their order are the same. Nothing depends on them: the readers accept both,
  the frozen set's digests are in the JSON, and `compare_outputs.py` normalises line endings. They stay
  as committed.
- **Frozen set:** digest `591667aacff41afbc6a056632b910bc9e45d7ddb91c4c44a0cdf29653ee29ec9`, 6,323
  images. **Image-reliance subset:** digest
  `6ca5a9558791bf0392aaa877f4d5b88a6614784c3801992aa4617216d9ec9260`, 1,000 images.
- The last three files were in `results_RCX2A.zip` and are committed 2026-12-23 (sections 3b and 4 ask
  for them).

**Deviations from the card's cells (notebook adaptations; the method is unchanged):**

1. The 26,920 release files (the receipt among them) are packed into a private SQLite dataset,
   `stamir/polypgen-raw-packed`, instead of `polypgen-raw`. The restore checks the file count, that
   every path is safe and each file's SHA-256.
2. `polypgen_describe.csv` and `polypgen_overlap.csv` were reused from a checkpoint, after checking the
   pinned commit, the preview receipt and the archive's MD5. The freeze ran the held-out filter itself.
3. One notebook with approval switches instead of three cells.
4. Clone retries and log redaction.

**The cell as run** is at the end of this section ("The cell of runs (3) to (6)").

### The decision to score (Soheil and Amir, 2026-12-22; recorded 2026-12-23)

**Go:** the 28 models of RC-X2S are scored on the frozen set. Decided by Soheil and Amir from the freeze's counts (small positives
1,435 overall, 798 without C4), before any model was scored.

### The cell of runs (3) to (6) (Amir's `PolypGen_Packed_Cell.txt`, received 2026-12-23, unchanged)

**A record of what ran, not a cell to run.** SHA-256
`7f54064bb6c1c850b40dba0d2bd99ca35bafa022ee5250160d571c9925335d62` (16,394 bytes). It holds no token, password or
image file name. Its `CHECKPOINT` is a zip of `commit.txt` (`038b210`) and of the three reports committed in
`c7fb4d5`, byte for byte (`polypgen_release.json`, `polypgen_describe.csv`, `polypgen_overlap.csv`).

Switches: run (3), the recovery, both false; run (4), the freeze, `FREEZE_APPROVED` true; runs (5) and (6),
the scan, both true. The scoring sessions restore the pack with `scripts/polypgen.py restore` (RC-X2S).

```python
# Private Kaggle notebook. Save Version > Save & Run All. Default: recover the raw dataset.
# Set FREEZE_APPROVED after RCX2A review. Set SCAN_APPROVED only after the team decision
# and commit of freeze reports. For later runs attach the corresponding saved datasets.
FREEZE_APPROVED = False
SCAN_APPROVED = False

import io, json, os, re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
base = "038b2105c107b2b2a1ab00ab6c701601e55ab4dc"
out, inputs = Path("/kaggle/working"), Path("/kaggle/input")
Path("/kaggle/temp").mkdir(exist_ok=True)
job = Path(tempfile.mkdtemp(dir="/kaggle/temp", prefix="rcx2-"))
repo = job/"code"
reports = job/"rcx2a"
reports.mkdir()
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HOME=str(job/"hf"),
           MEDCOMPRESS_OUTPUT_ROOT=str(job/"outputs"), MEDCOMPRESS_CACHE_ROOT=str(job/"cache"),
           MEDCOMPRESS_CHECKPOINT_ROOT=str(job/"checkpoints"), PYTHONUNBUFFERED="1",
           MEDCOMPRESS_SHARE_WITH="soheiljafarifard")
url = "https://github.com/Soheil-jafari/medvlm-compression-audit.git"
for attempt in range(3):
    repo = job/f"code{attempt}"
    if subprocess.run(["git","clone","-q","-b","research-loop","--single-branch",url,repo]).returncode == 0:
        break
    if attempt == 2:
        raise RuntimeError("GitHub clone failed.")
    time.sleep(15)
def git(*args):
    return subprocess.check_output(["git",*args],cwd=repo)
git("checkout","-q","--detach",base)
print("Pinned RC-X2 commit",base)
def pip(*args):
    subprocess.run([sys.executable,"-m","pip","install","-q",*args],cwd=repo,check=True)
pip("-r","requirements/base.txt","kaggle==2.2.5","six")
sys.path.insert(0,str(repo/"src"))
sys.path.insert(0,str(repo))
from medcompress.utils import kaggle_dataset as kd
from medcompress.data.polypgen import PREVIEW_RECEIPT
results = repo/"results/data"
def note(line):
    print(line,flush=True)
    with (reports/"log.txt").open("a") as f:
        print(line,file=f)
def run(script,*args,extra=None):
    with subprocess.Popen([sys.executable,"scripts/"+script+".py",*args],cwd=repo,
            env={**env,**(extra or {})},text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            line = re.sub(r"""[^ '"/*]+\.(?:jpe?g|png|tiff?|bmp|txt|csv|xml)""","<file>",line,flags=re.I)
            line = re.sub(r"(non-finite value in fp16): .*",r"\1 (IDs withheld)",line)
            note(line.rstrip())
    if p.returncode:
        raise RuntimeError(f"{script} stopped with code {p.returncode}")
def archive(name,folder,files):
    with zipfile.ZipFile(out/name,"w",zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.is_file():
                z.write(p,folder+"/"+p.name)
    print("Output:",name)
CHECKPOINT = 'UEsDBBQAAAAIAM5bll0E6MD1KAAAACkAAAAQAAAAcmN4MmEvY29tbWl0LnR4dAXBQQEAIAgDwL9pNhS0zob2r+Ad5nEQ2cR2OEQZkKs3WODLlNft8QFQSwMEFAAAAAgAzluWXRhA5yOzBAAACDAAABIAAAByY3gyYS9yZWxlYXNlLmpzb26tmktv4zYUhff5FYHXg5oPUY/uCg/aVdECXRaFQEl0olaWXElJxw3mv5eUKZHDYGpLcxaBwyuej/ceibBuwreHx8fdue/+VOW4+/5xN1xaFvMkjqnYfTDXZF8+169KX3vTQx2oKzsvEowQRqNpnr7QypOZtvu1ay7nn1TL9MX855dmrA+qHVX/UY4yf+Xf/VufZ8mr6oe6a7WK2khxGdWgxzyiGRNckNheOFXCwIuKlKSIq4RI8wuVQvL4GOsPkwwROz3785T4sW4mEoszmk2RhZ0mURJHaZRM4eEyjOqUT/PzRh3HvHsxXgiRpNOEum1Vn78z4s569/97/dC1pRxVq38q35k51yRKKY8JFzZe9iVnZtVS0kymCZ8Fc7n63jEb+lphPMkiO0V9GntZ6rXzuh27O6px/mqWcyXvxmc9mpN4+zInxqlI5jy7ptJ3XUd/nwKPt5f8cOfEfdlVer110/d5fr6UsnxWeX6/tNKfH9Uo62bI57n5b3X71Kgfe/1crMiimh4Dui+K7pP+3CisT/JJbZJPymGT9CSHv7YomS2WbRTaYjfI52I3SG2xq5XcFrviOf5CaIvdIJ+L3SC1xa5WRrbYaKPQFrtBPhe7QWqLXa0UtlixUWiL3SCfi90gtcWuVsa22HijcE55g/4bpLbaFcrrYj80TX7uhno03/h3awf194tqS2XG+1Y9SSP/pW0u5goluQ6hYBQJY0gYR8IiJEwgYTESliBhKRKWIWFAFkPuJgbNDLmbGHI3IRND5oXc5Mg9jtziyB2O3ODfsr/nL8hpb/uvNGaMY8Jo9j0Cxru+XKBwJHSQAKlAnuciiOh8hADfPYqQ2+M9jCCeZySI6IyEAFlo5Ire9yYVyPOMBBGdkRAgD41c0VffpAJ5npEgojMSAoxCI1f07DepQJ5nJIjojIQARWjkir8H3KQCeZ6RIKIzEgKMQyNX/KnhJhXI84wEEZ2REGASGpkAqUCeZySI6IyEANPQyBRIBfI8I0FEZyQEmIVGZkAqkOcZCSI6IxHA8DUS8UrlXiIxNOchhrc4CMGFrSFD9EnMtYYonuciiOh8hADD1pAh+iTmWkMUzzMSRHRGQoDv9jTkOfd2NYjnGQkiOiMhwLA1ZIg+ibnWEMXzjAQRnZEIYOgjkAmjOQ8xvMVBBC5srRFtpmusMTRnIIa3GIjAhS01or10DTWG5gzE8BYDEbiwlUa0la6RxtCcgRjeYiACF7bQiHbSNdAYmjMQw1sMRODC1hnRRrrGGUNzBmJ4i4EIXNgyI9pH1zBjaM5ADG8xMNtNtD8e5hOydTvUFfaI8JTx9VxtflZ9Pnbn/Hqi1p26PVBz5FbMB6cP5rgwJ/MB6wPXw2g5jnuIzGS2DM0ha0bSeRjrYTqPBvOfTs2KvTGZ1vIC0+LMl7BpCvEi/F1kyiLKvIhJhFJ/KZNL5IsSHYi5F0jDQGaOcXsMFkxgJn3BvAANFUYS+QEezDBj6jlgSom8+kVYrKkjo26cBAJTReIlORVBl6fq3KvXWv2TD89S3+TrmfhSFEodK1WUREqiZFomiaiIIIKqIiPkWKiyUIwyKQtWVWUiM5LyI02EjKpi9/D54T9QSwMEFAAAAAgAzluWXQKiZbrVAQAArAkAABsAAAByY3gyYS9wb2x5cGdlbl9kZXNjcmliZS5jc3a91j1v2zAQBuA9QP/JIaZIUWK8BQmQKUCH7oJiX2UiNKXow27/fUULsjn0SGZIJn/g9d35IUUJ/3TY6yPaEd6mfYMjDIh7OOLY6x2cajMh7HRl2rN7Oejm8OPu+fHXIwCDrjV/uwbtVh/rBgdQTJT3DOA/iZ2ZhhH7ATKpBJFZqmyfMuCyIDJnPR6qYz28h2MDfkxod0s1FpkpXGqypn5DY3AfqtW1gx71aR0/I2IWm/oakxEHDoJRhTyHUMxz4AkOoVK+A13Lc+DASyrmOcw9qZYrhIBcUhvLg3CxhA0hEiBCHX0IAdTsHoQrRq21B0HXWh1y4DzBIRTzHPIEh1Ap34Gu5TnkkOXU+ngOOagYhIQH8RCHkMCZikNIoE6kG8RcKku5MmQKhJsrAUJCKWJnZQEZE1RLjyKY8yzmXBzDFUvBKFIwCigLapE8jAJ4wcMYk3237dlCrhKukjWccfJ+dGNZw6Tg1Saa9HzWbBzpOizj8YPkOoJiFFjbd4faXiAG8tSxra0W2Uov2ep3a/aXm7jKP/2j7U+XeUHLGc+q18mM+ml+6sD+uR7r6iQ2K7f7vFn/u/uWby6DVu4tFNRqfUXn8ta5nLfVN3ZWt85qPgaWzv8AUEsDBBQAAAAIAM5bll1p9MPvjwAAABYBAAAaAAAAcmN4MmEvcG9seXBnZW5fb3ZlcmxhcC5jc3aNz80OwiAQBOC7iW8yh2prWn0ZgmUKJBQIUH/eXhpPVg+e5rDfbmb5iEx2pi+4LkqzIJMKM0uyI27SLcRohQv3NYzVZr+LwT2jpgca2FlqZgxN2wOfI0W1RFFMYjbBKXRb4CmTqMbZURZmEaZLjYLj16lfMknrcejPf9j6Bk7NFr6rCzkV1oW1LPqha1f2AlBLAQIUAxQAAAAIAM5bll0E6MD1KAAAACkAAAAQAAAAAAAAAAAAAACAAQAAAAByY3gyYS9jb21taXQudHh0UEsBAhQDFAAAAAgAzluWXRhA5yOzBAAACDAAABIAAAAAAAAAAAAAAIABVgAAAHJjeDJhL3JlbGVhc2UuanNvblBLAQIUAxQAAAAIAM5bll0ComW61QEAAKwJAAAbAAAAAAAAAAAAAACAATkFAAByY3gyYS9wb2x5cGdlbl9kZXNjcmliZS5jc3ZQSwECFAMUAAAACADOW5ZdafTD748AAAAWAQAAGgAAAAAAAAAAAAAAgAFHBwAAcmN4MmEvcG9seXBnZW5fb3ZlcmxhcC5jc3ZQSwUGAAAAAAQABAAPAQAADggAAAAA'
import sqlite3, hashlib, base64
PACKED = "polypgen-raw-packed"
DB = "polypgen.sqlite"
def pack_tree(root, dest):
    dest.mkdir()
    with sqlite3.connect(dest/DB) as db:
        db.execute("CREATE TABLE files (path TEXT PRIMARY KEY, digest TEXT, content BLOB)")
        for f in sorted(root.rglob("*")):
            if f.is_file():
                data=f.read_bytes()
                db.execute("INSERT INTO files VALUES (?,?,?)",(f.relative_to(root).as_posix(),hashlib.sha256(data).hexdigest(),data))
    db.close()

def unpack_tree(source, root, expected=26920):
    root.mkdir()
    db=sqlite3.connect(source.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        if db.execute("SELECT COUNT(*) FROM files").fetchone()[0]!=expected:
            raise RuntimeError("Unexpected packed file count.")
        for name,digest,data in db.execute("SELECT path,digest,content FROM files"):
            target=root/name
            if Path(name).is_absolute() or ".." in Path(name).parts or target.exists():
                raise RuntimeError("Invalid archive path.")
            if hashlib.sha256(data).hexdigest()!=digest:
                raise RuntimeError("Packed content failed verification.")
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:
                f.write(data)
    finally:
        db.close()

def detail(err):
    msg=str(err)
    for key in ("KAGGLE_KEY","KAGGLE_API_TOKEN","SYNAPSE_AUTH_TOKEN"):
        secret=os.environ.get(key)
        if secret:
            msg=msg.replace(secret,"[hidden]")
    msg=re.sub(r'(?i)(authorization|cookie|password|token|signature|api.key)\s*[:=].*',r'\1=[hidden]',msg)
    msg=re.sub(r'https?://\S+|\S+\.(?:jpg|jpeg|png|bmp|txt|xml|csv)\b','[hidden]',msg,flags=re.I)
    return " ".join(msg.split())[:400]

def restore_report(raw):
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(CHECKPOINT))) as z:
        def read(name):
            return z.read("rcx2a/"+name)
        release=json.loads(read("release.json"))
        if (read("commit.txt").decode().strip()!=base or
            release["preview_sha256"]!=(raw/PREVIEW_RECEIPT).read_text().strip() or
            release["archive"]["md5"]!="bd0c0b6d70a0c0b1a5a36f6a5a200205"):
            raise RuntimeError("Checkpoint does not match this release.")
        for name in ("release.json","polypgen_describe.csv","polypgen_overlap.csv"):
            (reports/name).write_bytes(read(name))
    note("Restored both report tables from the supplied checkpoint. Skipping dHash.")

def listing(api,ref):
    try:
        return kd.list_files(api,ref)
    except Exception as exc:
        if kd._not_found(exc) or kd._forbidden(exc):
            note("File listing unavailable: "+detail(exc))
            return {}
        raise

def ensure_saved(api,user,folder,slug):
    ref=user+"/"+slug
    files=kd.source_files([folder])
    users=["soheiljafarifard"]
    kd.check_polypgen_sharing(slug,files,users,owner=user)
    visible=listing(api,ref)
    if not visible and folder.is_relative_to(inputs):
        raise RuntimeError("Attached dataset listing cannot be verified. No upload attempted.")
    if not visible and not kd.dataset_exists(api,ref):
        try:
            kd.quiet_exit(api.dataset_metadata,ref,str(job/("metadata-"+slug)))
        except Exception as exc:
            if not (kd._not_found(exc) or kd._forbidden(exc)):
                raise
            stage=job/("stage-"+slug)
            stage.mkdir()
            if slug==PACKED:
                os.link(folder/DB,stage/DB)
            else:
                kd.pack(folder,stage,inside=True)
            meta={"id":ref,"title":slug,"isPrivate":True,"licenses":[{"name":kd.LICENSE}]}
            (stage/"dataset-metadata.json").write_text(json.dumps(meta))
            note("Creating private "+ref+" with "+str(len(files))+" source file(s).")
            result=api.dataset_create_new(str(stage),public=False,quiet=True,convert_to_csv=False,dir_mode="skip")
            status=kd._field(result,"status")
            error=kd._field(result,"error","error_message","errorMessage")
            note("Kaggle create response: status="+detail(status)+", error="+detail(error))
            if error or str(status).lower() in ("error","failed"):
                raise RuntimeError("Kaggle rejected dataset creation: "+detail(error or status))
    end=time.monotonic()+600
    last=None
    while not visible or len(visible)<len(files):
        try:
            state=str(api.dataset_status(ref)).lower()
        except Exception as exc:
            state=detail(exc)
        if state!=last:
            note("Kaggle status for "+ref+": "+state)
            last=state
        if state in ("error","failed"):
            raise RuntimeError("Kaggle processing failed for "+ref)
        visible=listing(api,ref)
        if len(visible)>=len(files):
            break
        if time.monotonic()>=end:
            raise RuntimeError("Still unverified after 10 minutes: "+ref+". Check the private dataset page before retrying.")
        time.sleep(30)
    if len(visible)!=len(files):
        raise RuntimeError("Dataset contains unexpected files. Sharing stopped.")
    kd.match_listing(visible,files)
    note("DATASET OK "+ref+" (names and sizes verified)")
    # Avoid changing access to an unrelated or differently shared dataset.
    def metadata():
        path=kd.quiet_exit(api.dataset_metadata,ref,str(job/("read-"+slug)))
        obj=json.loads(Path(path).read_text())
        obj=obj.get("info",obj)
        if obj.get("isPrivate",obj.get("is_private")) is not True:
            raise RuntimeError("Private status unconfirmed. Verify Settings > Sharing.")
        return {c["username"].lower() for c in obj.get("collaborators",[]) if c.get("username")} - {user}
    current=metadata()
    if current-set(users):
        raise RuntimeError("Unexpected collaborators. Review sharing before proceeding.")
    if not current:
        kd.share(api,ref,kd.dataset_title(slug),users,job/("share-"+slug))
    if metadata()!=set(users):
        raise RuntimeError("Dataset saved. Confirm Soheil-only sharing manually before continuing.")
    note("SHARE OK: private, soheiljafarifard only")

def main():
    if SCAN_APPROVED and not FREEZE_APPROVED:
        raise RuntimeError("Freeze review is required first.")
    given=kd.load_credentials()
    api=kd.kaggle_api()
    kd.check_login(api)
    user=kd.api_user(api,given)
    if user!="stamir":
        raise RuntimeError("Use the stamir account.")
    data=subprocess.check_output([sys.executable,"scripts/find_inputs.py","data"],cwd=repo,env=env,text=True).strip()
    if not data or not Path(data).is_dir():
        raise RuntimeError("Attach medcompress-data.")
    found=[p.parent for p in inputs.rglob(PREVIEW_RECEIPT) if "polypgen-raw" in p.parts]
    if len(found)>1:
        raise RuntimeError("Attach a single raw dataset.")
    raw=found[0] if found else job/"polypgen-raw"
    (reports/"commit.txt").write_text(base+"\n")
    attached=[p for p in inputs.rglob(DB) if PACKED in p.parts]
    if len(attached)>1 or (attached and found):
        raise RuntimeError("Attach only one PolypGen source.")
    if attached:
        note("Restoring private packed dataset.")
        unpack_tree(attached[0],raw)
    elif found:
        note("Using attached polypgen-raw. Skipping Synapse.")
    else:
        note("Restoring temporary raw files from verified Synapse release.")
        pip("--target",str(job/"synapse"),"synapseclient==4.15.0")
        run("polypgen_download","--out",raw,"--summary",reports/"release.json",extra={"PYTHONPATH":str(job/"synapse")})
    if not (raw/PREVIEW_RECEIPT).is_file() or len(kd.source_files([raw]))!=26920:
        raise RuntimeError("Expected 26,920 files including the pinned release receipt.")
    run("polypgen","layout","--root",raw,"--link-images",job/"links")
    restore_report(raw)
    archive("results_RCX2A.zip","rcx2a",list(reports.iterdir()))
    if found:
        ensure_saved(api,user,raw,"polypgen-raw")
    elif attached:
        ensure_saved(api,user,attached[0].parent,PACKED)
    else:
        packed=job/PACKED
        note("Packing 26,920 files for private upload.")
        pack_tree(raw,packed)
        ensure_saved(api,user,packed,PACKED)
    if not FREEZE_APPROVED:
        note("RECOVERY COMPLETE. Review RCX2A before freeze.")
        return
    frozen=job/"polypgen-external-set"
    tables=[results/n for n in ("polypgen_heldout_filter.csv","polypgen_external.csv","polypgen_external.json")]
    if SCAN_APPROVED:
        paths=[p.parent for p in inputs.rglob("external_test.csv") if "polypgen-external-set" in p.parts]
        if len(paths)!=1:
            raise RuntimeError("Attach the reviewed polypgen-external-set dataset.")
        frozen=paths[0]
        for table in tables:
            table.write_bytes(git("show","origin/research-loop:"+table.relative_to(repo).as_posix()))
    else:
        frozen.mkdir()
        run("polypgen","overlap","--root",raw,"--data-root",data,"--private-dir",frozen)
        run("polypgen","freeze","--root",raw,"--private-dir",frozen)
        archive("results_RCX2_freeze.zip","rcx2_freeze",tables)
        ensure_saved(api,user,frozen,"polypgen-external-set")
        print("FREEZE COMPLETE. Review small-polyp counts before the scan.")
        return
    scan=job/"scan"
    scan.mkdir()
    for model in ("student","teacher"):
        run("scan_vision_finite","--model",model,"--external",frozen,"--external-images",raw,"--out",scan,extra={"CUDA_VISIBLE_DEVICES":"0"})
    run("make_drop_list",scan/"vision_scan_student.csv",scan/"vision_scan_teacher.csv","--external")
    archive("results_RCX2_scan.zip","rcx2_scan",[results/"nonfinite_drop_external.csv"])
try:
    if SCAN_APPROVED:
        from importlib.metadata import version,PackageNotFoundError
        try:
            if tuple(map(int,version("torchao").split(".")[:2])) < (0,16):
                subprocess.run([sys.executable,"-m","pip","uninstall","-y","torchao"],check=True)
        except PackageNotFoundError:
            pass
    if FREEZE_APPROVED:
        pip("-r","requirements/base.txt","-r","requirements/train.txt")
    main()
except Exception as error:
    note("STOP: "+type(error).__name__+": "+detail(error))
    raise RuntimeError("RC-X2 stopped. See the preceding STOP line.") from None
finally:
    archive("results_RCX2A.zip","rcx2a",list(reports.iterdir()))
```

### Facts for the paper (counts only; computed from the committed files, 2026-12-23)

- **The held-out filter** checked the 8,036 labelled images (8,037 in the release, one without a mask)
  and removed 1,713 (21.3 %): 335 of 3,121 positives (10.7 %) and 1,378 of 4,915 negatives (28.0 %).
  By rule: cosine 477, crop 1,241, dHash 9 (an image can meet several). The crop rule dominates where
  the sequence frames are: C5 has 250 images removed, 244 of them by the crop rule; 221 of
  the 250 are negatives; unknown centre 870 of 1,104 (1,061 negatives). So the filter moved the composition towards positives, from
  38.8 % to 44.1 %. This is a property of the pre-registered filter, which is not changed.
- **Small positives:** 1,435 of 2,786 positives (51.5 %) lie below the training q1, against a quarter
  by construction in our training data: PolypGen's polyps cover less of the frame.
- **Centres:** 16 of the 46 sequence folders have a centre stated by the release (13 are C6;
  `seq11_neg` to `seq13_neg` are C5). `seq1` to `seq3` conflict (C5 against C6), so they are unknown.
  In all, 30 sequence folders and 3,723 frozen images are of unknown centre.
- **Negatives per centre after the filter:** C1 5, C2 27, C3 0, C4 69, C5 512, C6 183, unknown 2,741.
  **C3 has no negative**, so any measure that needs both labels is "not estimable" for C3 (reading of
  2026-12-18, stated here before any scoring). No performance per centre is planned (2026-12-25: added as exploratory, not
  pre-registered; pre-registration, section 10); the analysis without
  C4 has 727 negatives, so its measures that need both labels can be computed.
- **dHash, before the held-out filter:** 179 of the 8,037 images lie within 4 bits of a training
  image, 50 of a validation image and 27 of an internal (filtered) test image. The first scoring session
  counts what is left in the frozen set (RC-X2S). **How to read that count (research lead, 2026-12-23,
  before any scoring; `docs/decisions/polypgen_part_b_2026-12-13.md`):** the filter removes an image
  within 4 bits only if the same training image also has a crop correlation of at least 0.50 (or by
  cosine at least 0.86, or crop at least 0.70). What is left is close in dHash but below every
  pre-registered threshold, not a missed duplicate. It is reported with its share, stops nothing and
  removes nothing. The paper gives it in the limitations as a property of the filter, next to the
  count for our validation and test images.

### Part A, before the download (Amir, 2026-12-17; committed 2026-12-18 as sent, formatting only)

- **Checked:** 2026-12-17. Public Synapse project and release metadata, and the 2023 data paper. No dataset payload retrieved.
- **Release:** [PolypGen DOI](https://doi.org/10.7303/syn26376615), [Synapse project wiki](https://www.synapse.org/Synapse:syn26376615/wiki/613312), [compiled file syn45200214](https://www.synapse.org/Synapse:syn45200214). Archive name contains `v3`; Synapse lists file **V1 (Current)**, created 2022-11-16. Wiki last revised 2026-05-16. [Version metadata](https://repo-prod.prod.sagebase.org/repo/v1/entity/syn45200214/version) lists **3,419,253,506 bytes (3.42 GB; 3.18 GiB)**.
- **Licence and actual release conditions:** No named licence was visible in the public Synapse wiki or file annotations. Ali et al., [Scientific Data 10, 75 (2023), Data Records](https://www.nature.com/articles/s41597-023-01981-y), calls it “Creative Commons 4.0 International (CC BY).” The current Synapse wiki additionally says research use only, prohibits creating a new dataset or redistribution, explicitly disallows posting copies to Kaggle or other sites, and directs users to report data, anonymisation or annotation errors. For-profit organisations must fill out the wiki's form. Cite all three works listed by the wiki: [Scientific Data (2023)](https://doi.org/10.1038/s41597-023-01981-y), [Scientific Reports (2024)](https://doi.org/10.1038/s41598-024-52063-x), and [Medical Image Analysis (2021)](https://doi.org/10.1016/j.media.2021.102002).
- **Research / combined use / publication:** Academic research is expressly permitted. Reporting aggregate results is consistent with the wiki's instruction to cite and link the original data in articles; do not include dataset images or masks without permission. A separate PolypGen external test reported alongside Kvasir is not the same as making a combined dataset. The wiki does not expressly authorize private cross-dataset processing, pooled datasets, or private Kaggle storage; obtain clarification before creating any combined image set or placing raw data on Kaggle. Do not rely on the paper's CC BY wording to override the release's contrary conditions.
- **Access:** Synapse shows sign-in required and download disabled signed out. Public access-requirement metadata returned zero listed requirements for both the project and file. No signed-in access check, terms acceptance, or request was completed. No token was created or saved. Do not record “no DUA required” until the signed-in page is checked.

#### Centre distribution

Positive-catalogue counts use the prose in the paper because Fig. 2a has conflicting C5/C6 labels. Negative counts use the chart's colours and legend: the 1,755-frame purple wedge is C6 despite the duplicated C5 label.

| Centre | Institution | Positive catalogue | Negative-only | Total |
|---|---|---:|---:|---:|
| C1 | Ambroise Paré Hospital, France | 484 | 223 | 707 |
| C2 | Istituto Oncologico Veneto, Italy | 1,166 | 0 | 1,166 |
| C3 | Centro Riferimento Oncologico, IRCCS, Italy | 457 | 0 | 457 |
| C4 | Oslo University Hospital, Norway | 677 | 1,566 | 2,243 |
| C5 | John Radcliffe Hospital, UK | 458 | 731 | 1,189 |
| C6 | University of Alexandria, Egypt | 520 | 1,755 | 2,275 |
| **Total** | | **3,762** | **4,275** | **8,037** |

- **Comparison with Kvasir:** C4 is the run card's flagged potential shared centre. Same-hospital provenance for the exact Kvasir samples and image overlap have not been verified. Keep the planned no-C4 sensitivity analysis.
- **Sampling and identifiers:** 1,537 single frames; 2,225 sequence frames in the positive catalogue; 4,275 negative-only sequence frames, giving 6,500 sequence frames overall. The wiki shows 23 labelled folders in each of the positive and negative-only sequence groups. Use folder-derived sequence IDs for grouping; public documentation does not establish a reusable patient ID or full original-video ID across both stills and sequences.
- **Masks and negatives:** Binary JPEG masks are supplied for single frames and the positive-catalogue sequences; those sequences may contain empty masks. Negative-only sequences are images without masks. The 3,762 catalogue frames are not all polyp-positive. Fig. 2b shows 645 null entries. If each null entry corresponds to one empty frame, the inferred counts are 3,117 nonempty-mask images and 4,920 no-polyp images (4,275 negative-only + 645 empty). These are not verified archive counts. The paper's 3,447 is the count of polyp annotations, not the number of images with nonempty masks; a single frame can contain several instances. Other spatial labels: Pascal VOC bounding boxes and box-overlay images; no additional class counts verified.
- **Folder names from the Synapse wiki** (grouped notation, no per-image paths):
  - `PolypGen2021_MultiCenterData`
    - `data_C1` … `data_C6`: `bbox_Cn`, `bbox_image_Cn` (C6 is printed as `bbox_images_C6`), `images_Cn`, `masks_Cn`
    - `imagesAll_positive`
    - `sequenceData/negativeOnly/seq1_neg` … `seq23_neg`
    - `sequenceData/positive/seq1` … `seq23`: `bbox_seqN`, `bbox_image_seqN`, `images_seqN`, `masks_seqN`
    - `codes`
- **Downloaded:** No. No private Kaggle dataset created. No GPU or model run.
- **Overlap counts / commit:** Not run. No repository write was made.

### Notes on this record (research lead, 2026-12-18)

- **Access is unconfirmed.** The signed-in Synapse page has not been checked yet; Amir checks it when he
  next logs in. Until then "no access requirement" (section 3b, from the public metadata) stays
  unconfirmed.
- **Size: 3,419,253,506 bytes.** The download script's free-disk rule (`DISK_FACTOR` 2.2 x the archive,
  plus 1 GiB) asks for 8,596,099,537 bytes (8.60 GB) free in `/kaggle/temp` before the download. The
  peak is the archive and its extracted files together during the extraction (about 2 x the archive,
  6.84 GB, if the images hardly compress); the rule was sized for a staging copy that is no longer made,
  so it now leaves about 1.1 x the archive as a margin. **Since 2026-12-20 the staging copy is made
  again** (the save of `polypgen-raw`): the extracted release and the staging copy together are again
  about 2 x the archive, so the rule's margin is about 0.2 x the archive plus 1 GiB. Kaggle's free space there is not known here: the
  cell prints it and stops if it is short.
- **The centre table is a record of the paper, not of the archive.** Its positives come from the
  paper's prose, its negatives from Figure 2a's colours. The archive's own counts (`describe`, after the
  download) replace it.

## 7. Part B plan (agent, after part A; recorded 2026-10-31, before any model result)

Written so that the external test asks the same questions as the internal one:

- **Probes:** one image-level probe per PolypGen image, polyp present or absent, with the same
  template and display name: "Is there a polyp in this image? Answer yes or no."
  (`domain.probe.template` "Is there {finding} in this image? Answer yes or no.", display name
  "a polyp"; wording fix of 2026-10-31). Present = a mask with at least one polyp
  pixel; absent = an empty mask or a frame released without a polyp. One forward pass, log
  P(yes) against log P(no), as for the internal test.
- **Size strata from its masks, with OUR training quartiles:** the lesion area is the mask's
  polyp pixels over all image pixels (`data/masks.lesion_area_fraction`, as for Kvasir-SEG),
  and the strata use the frozen cut points q1 0.05676, q2 0.11336, q3 0.19932
  (`domain.small_findings.thresholds`), never quartiles of PolypGen itself. Small = below q1.
  The count of small polyps is reported with the small-finding recall and its interval.
- **The same near-duplicate check against our training images:** the held-out filter of D02
  amendment 6 applied to PolypGen against our training split, with the same settings as for
  our test (full-view cosine >= 0.86 with the pinned DINOv2-small embeddings, or a crop
  correlation >= 0.70, or within 4 dHash bits with a crop correlation >= 0.50). Images it
  flags are removed and counted, as for our test. (Step 5's dHash count comes first; the
  embedding check needs code in part B.)
- **Endpoints on PolypGen:** the small-finding recall and the lesion-mask effect (polyp is the
  mask finding), the per-finding sensitivity and specificity of polyp, and the flip analysis
  (section 11 of the pre-registration). The other two findings (ulcerative colitis,
  oesophagitis) have no labels there, so the multi-finding metrics are internal only.
- **Code:** a PolypGen loader (aggregate counts only leave the machine), the split
  `external_test` in the evaluation, its outcomes file, the comparisons on it, and the
  verdicts for each test.
