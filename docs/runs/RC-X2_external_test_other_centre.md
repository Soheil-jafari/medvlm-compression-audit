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
  rule are unchanged. **The cells of sections 3b and 3c are not to be run until the next commit
  brings them up to date** (a private `polypgen-raw` dataset, shared with Soheil only).
- Status: `blocked` until the download (2026-11-08; after it, the fp16 vision scan of the second amendment of 2026-11-13: images non-finite for the student or the teacher are dropped for every arm before any test evaluation): the licence is recorded from the paper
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
   (2026-12-17). It also runs step 5; it saves counts only, never the release (its page's terms).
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

**Not run until the authors answer (research lead, 2026-12-18; section 1).** Kept for when they
allow a private Kaggle session that downloads at run time and saves nothing.

**Settings.** Amir's account, CPU, Internet on, input `medcompress-data` only. One Secret attached:
`SYNAPSE_AUTH_TOKEN` (View and Download scopes; **the new token**, after the old one is revoked). The
script reads it from Kaggle Secrets and nowhere else, and never prints or writes it: it is never
typed in a cell. **First** sign in on https://www.synapse.org/Synapse:syn26376615 and record the
page's wording in section 6. The release goes to `/kaggle/temp`, which Kaggle does not keep with the
notebook; `/kaggle/working` gets counts only. Free space needed there: 2.2 times the archive plus 1 GiB (the cell
checks it): 8.60 GB for the 3,419,253,506-byte archive (section 6). Time: not measured; about 1 h is expected (an estimate).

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
rm -rf "$OUT" "$RAW" "$LINKS" /kaggle/working/results_RCX2A.zip; mkdir -p "$OUT" "$TMP"
hide() { sed -uE "s#[^ '\"/*]+\.(jpe?g|png|tiff?|bmp|txt)#<file>#gI"; }   # no file name in the output or the zip
run() { "$@" 2>&1 | hide | tee -a "$OUT/log.txt"; }
finish() {        # always leaves results_RCX2A.zip (counts only)
  cp results/data/polypgen_describe.csv results/data/polypgen_overlap.csv "$OUT/" 2>/dev/null
  git log -1 --format=%H > "$OUT/commit.txt"
  python -c "import shutil; shutil.make_archive('/kaggle/working/results_RCX2A', 'zip', '/kaggle/working', 'rcx2a')"
  echo "exit $1"; ls -l /kaggle/working/results_RCX2A.zip; exit $1
}
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
pip install -q --target "$TMP/synapse_pkgs" "synapseclient==4.15.0" \
  || { echo "STOP: synapseclient was not installed"; finish 1; }  # its own folder: no other package changes
DATA=$(python scripts/find_inputs.py data) || finish 1
# 1-3: login, access, disk, download, counts
run env PYTHONPATH="$TMP/synapse_pkgs" python scripts/polypgen_download.py --out "$RAW" \
  --summary "$OUT/release.json" || finish 5
# 4: the layout against the loader's rules, and where a sequence's centre could be read
run python scripts/polypgen.py layout --root "$RAW" --link-images "$LINKS"; CODE=$?
if [ "$CODE" = 0 ]; then   # 5: the counts, and the dHash overlap on the images alone
  run python scripts/polypgen.py describe --root "$RAW" || CODE=1
  run python scripts/prepare_data.py overlap --data-root "$DATA" --images "$LINKS" --name polypgen \
    --dedup-threshold 4 || CODE=1
fi
finish $CODE   # the release stays in /kaggle/temp: its page does not allow it on Kaggle
```

Send `results_RCX2A.zip` and the printed output. The zip holds `log.txt`, `release.json` (the
archive's Synapse id, version, file name, size and MD5; files per top-level folder), `commit.txt` and
the two count files. Exit codes: 0 everything ran (sequences without a centre are printed as
`CENTRE UNKNOWN`, a recorded state since the amendment of 2026-12-18, not a stop); 5 access,
entity, disk or download; 6 the layout differs, or the authors' map does not fit it (the list says
how); 1 another step. With the authors' map, add `--centre-map <its file>` to `layout`.

## 3c. The cells after it, in order

**On hold (2026-12-17; research lead, 2026-12-18):** both cells read `polypgen-raw`, which is not
saved (section 3b), and nothing is downloaded on Kaggle until the authors answer. The centres are
settled (amendment of 2026-12-18): `layout` no longer stops on sequences without a centre, and
`freeze` records them (`polypgen_external.json`, `centres`: the branch, the map's source and
SHA-256, the images and clusters of unknown centre). With the authors' map, `layout`, `overlap`
and `freeze` take `--centre-map <its file>`. The cells are brought up to date once the answer
says where the data may be.

| # | What | Account | Inputs | Time (estimates) | Starts when |
|---|---|---|---|---|---|
| 1 | The held-out filter (`overlap`) and the **freeze** (cell below) | Amir, CPU | `medcompress-data`, `polypgen-raw` | about 1 to 2 h: DINOv2 embeddings of 4,513 training and about 8,000 PolypGen images on a CPU (RC-D1-embed planned 20 to 50 min for 6,449 images on a CPU, never tested) | the research lead has read `results_RCX2A.zip` and section 6 |
| - | **Stop.** The number of small polyps in the frozen set is reported (a count), and the team decides whether the external test is worth about 45 GPU h | - | - | - | - |
| 2 | The fp16 vision scan, student then teacher, and the drop list (cell below) | Amir, one T4 | `medcompress-data`, `polypgen-raw`, `polypgen-external-set` | under 1 h (the internal scan's time was not recorded) | the freeze's three files are committed |
| 3 | RC-X2S | - | - | - | blocked; no cell yet |

**Cell 1: the filter and the freeze** (Internet on; the Kaggle Secrets attached).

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
MEDCOMPRESS_SHARE_WITH=soheiljafarifard,alexbd79 python scripts/save_dataset.py --name polypgen-external-set --src "$SET"
grep -E "polypgen_external:(images|positives|negatives|small_positives|clusters)," "$OUT/polypgen_external.csv"
echo "STOP HERE: send results_RCX2_freeze.zip; no scoring cell runs before the team's decision"
```

**Cell 2: the vision scan** (one T4; Internet on; after cell 1's files are committed).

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
OUT=/kaggle/working/rcx2_scan; rm -rf "$OUT"; mkdir -p "$OUT"
RAW=$(find /kaggle/input -type d -name polypgen-raw | awk '{print length($0), $0}' | sort -n | tail -1 | cut -d' ' -f2-)
SET=$(dirname "$(find /kaggle/input -name external_test.csv | head -1)")
[ -n "$RAW" ] && [ -f "$SET/external_test.csv" ] || { echo "STOP: polypgen-raw or polypgen-external-set is not attached"; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
for M in student teacher; do
  python scripts/scan_vision_finite.py --model $M --external "$SET" --external-images "$RAW" --out "$OUT" || exit 1
done
python scripts/make_drop_list.py "$OUT/vision_scan_student.csv" "$OUT/vision_scan_teacher.csv" --external || exit 1
cp results/data/nonfinite_drop_external.csv "$OUT/"
python -c "import shutil; shutil.make_archive('/kaggle/working/results_RCX2_scan', 'zip', '/kaggle/working', 'rcx2_scan')"
```

Its zip holds hashed ids only.

**Tested here:** the download cell from start to end on a synthetic release with the published folder
names and synthetic shared data, with a fake Synapse client. **Not tested here:** a logged-in download (the client's calls were tried without an account up to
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
  own line, and `save_dataset.py` refuses any other list for PolypGen data (next commit).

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
  so it now leaves about 1.1 x the archive as a margin. Kaggle's free space there is not known here: the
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
