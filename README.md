<div align="center">

# What Compression Forgets

**We removed 30 % of a medical AI model's decoder. On an external test, its average score didn't move.<br>
It went from finding 66 small polyps in 100 to 55.**

[![CI](https://github.com/Soheil-jafari/medvlm-compression-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Soheil-jafari/medvlm-compression-audit/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-5FE3C0)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-FFB07C)](pyproject.toml)
[![Plan frozen before compression](https://img.shields.io/badge/plan-frozen%20before%20compression-FF5C74)](docs/preregistration.md)

[What we found](#what-we-found) · [What to do about it](#if-you-compress-a-medical-model) · [Limits](#what-this-does-not-show) · [Rebuild the numbers](#rebuild-the-numbers) · [Paper source](paper/tmlr)

<img src="docs/assets/hero.svg" alt="Animation. Of 100 small polyps on PolypGen, the original model finds 66. With 30 % of its decoder pruned it finds 55, at the same balanced accuracy of 0.75. With its threshold set again it finds 65. With whole layers removed and the threshold set again, 59." width="100%">

</div>

Hospitals can't always run a large AI model, so models get compressed: fewer bits, fewer parts, or a smaller network. The usual
proof that nothing broke is one average score. We checked what that score hides, on an endoscopy model that answers questions about
images, by counting the cases that matter most and are easiest to miss: **small polyps**.

## What we did

<img src="docs/assets/study.svg" alt="A 7B teacher trains a 3B student. The student is compressed with fewer bits, by removing parts or layers, or by a clinical score. A native 2B model is the alternative. All are tested on our source, with 19 small polyps, and on PolypGen, from six centres, with 1,424." width="100%">

One 3B vision-language model, compressed by quantization, pruning and distillation, compared at the memory each version **really
uses**. We tested them on our own held-out images and on [PolypGen](https://doi.org/10.1038/s41597-023-01981-y), an external set from six
centres. The questions, measures
and statistics were [written down and frozen](docs/preregistration.md) before the first compression run, and every later change is in
that file with its date.

## What we found

| Model | Peak memory | Balanced accuracy | Small polyps found | Change once the false-alarm rate is equal |
|:--|--:|--:|--:|:--|
| Original, 3B | 7.62 GB | 0.750 | **0.660** | |
| 8-bit (GPTQ) | 4.92 GB | 0.750 | **0.664** | 0.000 [−0.004, 0.005] |
| 4-bit (GPTQ) | 3.52 GB | 0.750 | **0.642** | −0.004 [−0.017, 0.011] |
| 30 % pruned, by magnitude | 6.11 GB | 0.751 | **0.552** | −0.010 [−0.044, 0.029] |
| 30 % pruned, our clinical score | 6.13 GB | 0.748 | **0.497** | −0.024 [−0.082, 0.016] |
| 30 % pruned, whole layers | 6.06 GB | 0.737 | **0.492** | −0.066 [−0.113, −0.031] |
| Native 2B, 4-bit | 2.29 GB | 0.843 | **0.732** | 0.204 [0.096, 0.313] |

<sub>PolypGen, one training seed, 1,424 small polyps. "30 % pruned": 30 % of the decoder's bytes removed. Brackets: 95 % intervals over video sequences. The last column is
post hoc: added after the results were known. All 22 models are in Table 1 of the paper.</sub>

**1. The average hid the loss.** On PolypGen, all seven models pruned by 30 % kept a balanced accuracy of 0.72 to 0.76, against 0.75, and all
seven found 10 to 20 fewer small polyps in 100. On our own test the average did fall, to between 0.63 and 0.80 from 0.85. With only 19 small
polyps, that test could not show what happened to them.

**2. Most of it was caution, not blindness** (post hoc). Pruning had made the models say "yes" less often. Read at the same false-alarm rate,
six of the seven were no longer clearly worse at finding small polyps. The one with whole layers removed still was. Our own clinical model had
also lost some of its ability to tell small polyps from images without one.

<img src="docs/assets/cautious.svg" alt="Change in small-polyp recall for 16 compressed or small models. At the shipped threshold the pruned models lie far below the original. At equal specificity most of them lie close to zero, except layer removal and pruning by 45 %." width="100%">

<sub>PolypGen, post hoc. Zero is the original model. Hollow: with the threshold each model was shipped with. Filled: at the original's false-alarm rate, with
95 % intervals. Right: a measure that needs no threshold. Lines left of zero are losses.</sub>

**3. A new threshold helps, but it has to be checked** (post hoc). Fitted on 64 labelled PolypGen images, with the original model as the yardstick, it was
good enough on average for all seven, but reliable for none. With about 3,100 images it was reliable for four. The images came from the
same centres, and most of those without a polyp are frames of a few videos, not separate patients.

**4. What is lost depends on the disease.** On our own test the same pruned models could still tell polyps apart but lost ulcerative colitis,
some of them to below chance. No threshold repairs that. It was a weak spot from the start: the original model found only 28 % of the colitis images.

**5. Our own idea failed.** We proposed to prune by clinical importance. On PolypGen it found fewer small polyps than pruning by the size of the
weights, and on our own test the two tied. We report that like everything else.

**6. The memory is better spent elsewhere.** On PolypGen, quantization kept the small polyps that pruning lost, in less memory. A natively
small 2B model did better there than every compressed version of the 3B one. Three cautions: it found more small polyps than the original in
only four of the six centres, it is a newer model, and it may have seen PolypGen images before we trained it.

<img src="docs/assets/memory.svg" alt="Small-polyp recall against measured memory. Quantized models keep the original's recall with less memory, pruned models lie below it, and the native 2B models lie above it." width="100%">

<sub>PolypGen. Each point is one model. Up is better, left is smaller. Dashed: the original model. The right half is
post hoc.</sub>

## If you compress a medical model

1. **Fit a new threshold** where the model will be used, and check it on further images. If the model still fails, don't use it.
2. **Report recall by lesion size**, next to a measure that needs no threshold.
3. **Count the hard cases in your test.** Ours had 19 small polyps and could not show the loss. 1,424 could.
4. **Compare at measured memory**, and include quantization and random removal.
5. **Try a small model first.**

## What this does not show

- **It is exploratory.** The plan had a stopping rule, and it fired. We report intervals and no p-values.
- **One model family, one field, three findings.** Other models may behave differently.
- **A threshold fitted in one hospital may not hold in another,** or a year later. We did not test that.
- **The threshold analyses are *post hoc*:** we added them after we had seen the results.
- **One of the six centres** may be the hospital that our training images came from. Leaving out its images, and all
  images of unknown centre, changed none of the readings of our four hypotheses.

> [!WARNING]
> Nothing here is fit for clinical use. No model in this study should be used on patients.

## Rebuild the numbers

The result tables of the paper, and most numbers in its text, come from committed files, nearly all of them in
[`results/`](results). This needs only Python:

```bash
git clone https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit
python paper/tmlr/scripts/build_values.py results paper/tables paper/tmlr
git diff --stat paper/tmlr    # prints nothing: the same files come out
```

To work on the code (no GPU needed):

```bash
python -m venv .venv && source .venv/bin/activate
make install-dev
make lint test
python scripts/run_experiment.py --list    # every experiment of the study
```

| Where | What |
|:--|:--|
| [`docs/preregistration.md`](docs/preregistration.md) | the frozen plan and every dated change to it |
| [`docs/decisions_log.md`](docs/decisions_log.md) | who decided what, and when |
| [`docs/study_design.md`](docs/study_design.md) | the experiments, their short names (such as E2 or E7), seeds and budgets |
| [`results/`](results) | all aggregate results |
| [`src/medcompress/`](src/medcompress) | compression, evaluation and statistics |
| [`paper/tmlr/`](paper/tmlr) | the paper and the scripts that build it |

## Data

No image, model weight or model answer to an image is in this repository. Two short lists name, by our own numbers, the images that a model
could not process. The pictures above are drawings and charts.
[Kvasir-VQA-x1](https://huggingface.co/datasets/SimulaMet/Kvasir-VQA-x1), Kvasir-SEG and PolypGen come from their owners, under their own terms
([data policy](docs/data_policy.md)).

## Cite

The paper is a manuscript in preparation. Until it is out:

```bibtex
@misc{jafarifard2026compression,
  title  = {What Compression Forgets: An Audit of Pruning, Quantization and Distillation
            in a Medical Vision-Language Model},
  author = {Jafarifard Bidgoli, Soheil and Hosseini, Amirhossein},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/Soheil-jafari/medvlm-compression-audit}
}
```

**Soheil Jafarifard Bidgoli** and **Amirhossein Hosseini** · code under the [MIT licence](LICENSE)
