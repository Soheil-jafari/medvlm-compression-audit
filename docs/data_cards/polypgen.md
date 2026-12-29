# Data card: PolypGen

> Filled from run card RC-X2 (sections 3b, 3c and 6) and the committed counts
> (`results/data/polypgen_*`), 2026-12-23. No images, file names or patient identifiers.

| Field | Value |
|---|---|
| Name and version | PolypGen, `PolypGen2021_MultiCenterData_v3.zip` (Synapse `syn45200214`, version 1, 2022-11-16) |
| Owner on the team | Amir |
| Source (verified URL / hub ID) | Synapse project `syn26376615`, https://doi.org/10.7303/syn26376615; the archive's size and MD5 in `results/data/polypgen_release.json` |
| Reference (key in `paper/tmlr/references.bib`) | TODO; the project page asks for three papers: Sci Data 10, 75 (2023); Sci Rep 14, 2032 (2024); Med Image Anal 2021, 102002 |
| Licence and terms | the data paper says CC BY 4.0; the project page is stricter (no redistribution). Permission of the corresponding author, 2026-12-20: processing in private Kaggle sessions, a private copy visible to Soheil and Amir only, results and non-image metadata may be published (RC-X2 section 6) |
| Access type (open / registration / restricted) | Synapse account; no access requirement listed |
| Domain and modality | colonoscopy, single frames and video sequence frames |
| Role in this project | external test, co-primary (split `external_test`); never trained or tuned on |
| Config | none; the loader is `src/medcompress/data/polypgen.py` |

## Content

- Images: 8,037 in the release (1,537 single frames, 6,500 frames of 46 sequence folders); 8,036
  labelled, 1 without a matching mask (left out).
- Labels: polyp present or absent, from the masks or the negative-only folders: 3,121 positives and
  4,915 negatives. No other finding is labelled, so the multi-finding measures are internal only.
- Lesion masks: polyp.
- Patient ids: none. Each sequence folder is one bootstrap cluster; a single frame is its own.
- Centres: six. A single frame's folder gives its centre. The release states one for 16 of the 46
  sequence folders (13 C6, 3 C5); `seq1` to `seq3` conflict (C5 against C6) and count as unknown.

## The frozen set

Frozen 2026-12-22 (`results/data/polypgen_external.json`: digests, size). Counts before the
non-finite drop:

| | Images | Positives | Negatives | Small positives | Clusters | Image-reliance subset |
|---|---|---|---|---|---|---|
| All | 6,323 | 2,786 | 3,537 | 1,435 | 1,334 | 1,000 |
| Without C4 (known centres only) | 2,393 | 1,666 | 727 | 798 | 1,097 | 379 |
| C1 | 243 | 238 | 5 | 108 | 243 | 39 |
| C2 | 271 | 244 | 27 | 112 | 271 | 43 |
| C3 | 323 | 323 | 0 | 161 | 323 | 51 |
| C4 (Oslo) | 207 | 138 | 69 | 82 | 207 | 33 |
| C5 | 689 | 177 | 512 | 111 | 181 | 109 |
| C6 | 867 | 684 | 183 | 306 | 79 | 137 |
| Unknown centre (30 sequence folders) | 3,723 | 982 | 2,741 | 555 | 30 | 588 |

- **Non-finite in fp16:** 19 images (student 19, teacher 0) are dropped from every arm
  (`results/data/nonfinite_drop_external.csv`, hashed ids), so 6,304 are scored.
- **C3 has no negative:** a measure that needs both labels is "not estimable" there (reading of
  2026-12-18). No performance per centre is planned.

## Deduplication

- Rule: the held-out filter of D02 amendment 6 against our training split, with the settings of our own
  filtered test (cosine at least 0.86, or crop correlation at least 0.70, or within 4 dHash bits with a
  crop correlation of at least 0.50).
- Removed: 1,713 of 8,036 labelled images (21.3 %): 335 of 3,121 positives (10.7 %), 1,378 of 4,915
  negatives (28.0 %). By rule: cosine 477, crop 1,241, dHash 9 (an image can meet several).
- Before the filter, 179 images lay within 4 dHash bits of a training image, 50 of a validation image
  and 27 of an internal (filtered) test image.

## Known limitations and biases

- **The filter shifts the composition** towards positives (38.8 % to 44.1 %): it removes a larger share
  of the negatives, mostly sequence frames by the crop rule. This is a property of the pre-registered
  filter.
- **Small polyps are over-represented** against our training data: 1,435 of 2,786 positives (51.5 %)
  lie below our training q1, a quarter by construction there. PolypGen's polyps cover less of the frame.
- **Most images have no known centre** (3,723 of 6,323); they count in the overall analysis only.
- **Some frozen images may lie within 4 dHash bits of a training image.** The filter removes such an image
  only if the same training image also has a crop correlation of at least 0.50 (or by cosine at least
  0.86, or crop at least 0.70), because dHash alone is the weakest signal. What is left is close in dHash
  but below every pre-registered threshold, not a missed duplicate; nothing more is removed (research
  lead, 2026-12-23). The first scoring session reports the count and its share: a property of the filter.
- **The filter compares with the training split only**, so a few images may be near-identical to an
  internal validation or test image: the two co-primary tests then share a few scenes. The first
  scoring session counts them.
- C4 is Oslo; whether it shares a hospital with a Kvasir source has not been verified, hence the
  analysis without C4.
