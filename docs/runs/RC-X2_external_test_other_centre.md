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
- Status: `blocked` until the download (2026-11-08; after it, the fp16 vision scan of the second amendment of 2026-11-13: images non-finite for the student or the teacher are dropped for every arm before any test evaluation): the licence is recorded from the paper
  (Ali et al., Sci Data 2023: **CC BY 4.0**, research use allowed, citation and acknowledgement
  required; the paper's commercial-use wording is inconsistent, irrelevant for academic use);
  confirming the Synapse page's terms is Amir's step when he downloads, and does not block the
  freeze. The loader and the overlap check are written (`src/medcompress/data/polypgen.py`,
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
   (2026-12-17). It also runs step 5 and saves the release as the private dataset `polypgen-raw`.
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

**What the release is (its public Synapse metadata, read 2026-12-17 without an account; nothing
downloaded).** `syn26376615` is a project with **two archives**: `PolypGen2021_MultiCenterData_v2.zip`
(`syn29367913`, 2022-04-12) and `PolypGen2021_MultiCenterData_v3.zip` (`syn45200214`,
2022-11-16), 5.99 GB together. Syncing the project would fetch both, every image twice, so the
cell downloads v3 only (research lead to confirm). Synapse lists no conditions of use to accept
for it (level OPEN); an account and its token are still needed, and the cell checks the account's
own access before it downloads.

**Before it runs: the layout.** Whether the loader fits the release **is not known** until Amir's
record of the folder structure (step 3) arrives. The cell checks it and stops if it differs. The
loader (`src/medcompress/data/polypgen.py`) assumes:

| Assumed | If not | What the paper's text says (arXiv 2106.04463v3) |
|---|---|---|
| every image has a centre token (`C1` to `C6`) in its path | the image's centre is unknown and the analysis without C4 cannot leave it out | single frames lie in one folder per centre; **sequence folders are named by number, with no centre mentioned** |
| `seq<k>` folders name one video each | `seq1` and `seq1_neg` would be read as one video (one bootstrap cluster) | positive sequences `seq1` to `seq23`, negative ones `seq1_neg` to `seq23_neg` |
| the folder with the images has `images` in its name and its masks lie in the same path with `masks` | the images count as unlabelled and are left out | image and mask folders per centre; their exact names are not given |
| frames without a polyp lie under a folder whose name starts with `negative` | they count as unlabelled | a folder of negative sequences; its exact name is not given |
| no other folder holds images | drawn-box copies would be read as further images | a folder of images with the boxes drawn is mentioned |

The first two rows probably differ. The loader is changed only once the real names are known
(no guess); if the sequences have no centre in the release, the research lead decides how the
analysis without C4 treats them. **For Amir in step 3:** Synapse shows
the two archives, not the folders inside them, so without a download he can report only what the
project's pages say; the question there is whether anything gives each sequence's centre. The real
names come from this cell's own list (folder patterns and counts, no file name). So its first run
may well stop with exit 6, and with `SAVE_ANYWAY=no` the release is then downloaded again later;
`yes` saves the raw release in that case (still exit 6, nothing read further). The research lead
chooses.

**Settings.** Amir's account, CPU, Internet on, input `medcompress-data` only, Secrets attached:
`SYNAPSE_AUTH_TOKEN` (View and Download scopes), `KAGGLE_USERNAME`, `KAGGLE_KEY`. **First** sign in
on https://www.synapse.org/Synapse:syn26376615 and accept the conditions of use if the page asks.
The release goes to `/kaggle/temp`, not `/kaggle/working` (20 GB of output, kept with the
notebook). Free space needed there: 2.2 times the archive plus 1 GB (the extracted files and the
copy `save_dataset.py` packs; the archive is deleted in between), about 7.6 GB for a 3 GB archive;
the cell checks it. Time: not measured; about 1 h is expected (an estimate).

```bash
%%bash
set -o pipefail
SAVE_ANYWAY=no    # yes: if the layout differs, still save the raw release (so it is not downloaded again)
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
pip install -q "kaggle==2.2.5" six
pip install -q --target "$TMP/synapse_pkgs" "synapseclient==4.15.0" \
  || { echo "STOP: synapseclient was not installed"; finish 1; }  # its own folder: no other package changes
DATA=$(python scripts/find_inputs.py data) || finish 1
python -c "from medcompress.utils.kaggle_dataset import load_credentials as c; c()" 2>/dev/null \
  || { echo "STOP: the Secrets KAGGLE_USERNAME and KAGGLE_KEY are not attached"; finish 1; }
# 1-3: login, access, disk, download, counts
run env PYTHONPATH="$TMP/synapse_pkgs" python scripts/polypgen_download.py --out "$RAW" \
  --summary "$OUT/release.json" || finish 5
# 4: the layout against the loader's rules
run python scripts/polypgen.py layout --root "$RAW" --link-images "$LINKS"; LAYOUT=$?
[ "$LAYOUT" = 0 ] || [ "$SAVE_ANYWAY" = yes ] || finish 6
CODE=$LAYOUT
if [ "$LAYOUT" = 0 ]; then   # 5: the counts, and the dHash overlap on the images alone
  run python scripts/polypgen.py describe --root "$RAW" || CODE=1
  run python scripts/prepare_data.py overlap --data-root "$DATA" --images "$LINKS" --name polypgen \
    --dedup-threshold 4 || CODE=1
fi
# 6: the raw release as one private dataset
run env MEDCOMPRESS_SHARE_WITH=soheiljafarifard,alexbd79 \
  python scripts/save_dataset.py --name polypgen-raw --src "$RAW" || CODE=1
finish $CODE
```

Send `results_RCX2A.zip` and the printed output. The zip holds `log.txt`, `release.json` (the
archive's id, version, size and MD5; files per top-level folder), `commit.txt` and the two count
files. Exit codes: 5 access, disk or download; 6 the layout differs (the list says how); 1
another step.

## 3c. The cells after it, in order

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

**Tested here:** the download cell from start to end on a synthetic release and synthetic shared
data, with a fake Synapse client and a fake save. **Not tested here:** a logged-in download (the client's calls were tried without an account up to
the access check, on public metadata), the real folder names, and every time and disk figure.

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

- Checked by / date:
- Release opened (URL, version or date):
- Licence (exact name, where stated); research use / use with other data / publishing results
  (allowed or not); conditions:
- Centres (as stated, images per centre) and our sources' centres; shared centre (yes / no /
  which):
- Images (single frames; sequence frames); patient, video or sequence ids (yes / no):
- Polyp masks (images with a polyp; empty masks or frames without a polyp); several polyps per
  mask (yes / no); mask format:
- Other labels (classes and counts):
- Downloaded (yes / no; the private dataset's name):
- Overlap counts (`results/data/polypgen_overlap.csv`, commit used):
- Anything unusual:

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
