# What Compression Forgets

**What Compression Forgets: An Audit of Pruning, Quantization and Distillation in a
Medical Vision-Language Model**

We take one generative medical vision-language model (image + question -> answer)
and compress it in several ways (post-training quantization, quantization-aware
distillation, generic structured pruning, output-similarity layer pruning, and our
clinically weighted pruning criterion) to the same **measured** memory or latency
budget. We then ask which compression method silently damages small-lesion recall,
rare-finding recall, image reliance, calibration and hallucination behaviour, even
when average accuracy holds. Our one new method is a structured-pruning criterion
that scores units by how much fixed yes/no finding probes depend on them, weighted
by capped inverse prevalence and clinical importance.

The design of the study: [`docs/study_design.md`](docs/study_design.md).

> **Status: scaffolding only. No methods are implemented.** Every algorithm is a
> documented stub that raises `NotImplementedError`. Only infrastructure (config
> loading, experiment registry, CLI parsing, small utilities) runs. No data, model
> weights or results are in this repository.
>
> **Progress:** [`docs/agent/STATUS.md`](docs/agent/STATUS.md). **Definition of
> done:** [`docs/FINAL_GOAL.md`](docs/FINAL_GOAL.md). Work is planned in stages
> S00-S12 ([`docs/stages/`](docs/stages/README.md)) and advanced in small
> iterations on the `research-loop` branch ([`docs/agent/PROTOCOL.md`](docs/agent/PROTOCOL.md)).

## Quickstart

### Kaggle / Colab

Open `notebooks/kaggle_template.ipynb`. It clones the repo, installs it, sets paths
through environment variables and runs a script. Attach your **own** dataset access;
see `docs/data_policy.md`.

### Local (light dependencies, no GPU)

```bash
git clone https://github.com/Soheil-jafari/medvlm-compression-audit.git
cd medvlm-compression-audit
python -m venv .venv && source .venv/bin/activate
make install-dev          # base + dev requirements, editable install, pre-commit hooks
make lint test
python scripts/run_experiment.py --list
python scripts/run_experiment.py --exp E7 --budget B2 --seed 0 --plan-only
```

GPU sessions additionally run `make install-train`. Paths are set with
`MEDCOMPRESS_DATA_ROOT`, `MEDCOMPRESS_CACHE_ROOT`, `MEDCOMPRESS_CHECKPOINT_ROOT`,
`MEDCOMPRESS_OUTPUT_ROOT` and `MEDCOMPRESS_RESULTS_ROOT`, or per run with
`-o paths.data_root=/path`.

## Team

Authors: **Soheil** (lead; teacher/student setup, distillation, quantization, recovery, data,
evaluation and statistics) and **Amir** (pruning, the clinical criterion, efficiency). Farzan
left the project on 2026-11-08. The pre-registration freeze needs
both authors' approval. See `docs/team.md` for review rules.

## Policies

- Data: [docs/data_policy.md](docs/data_policy.md). No data, images, checkpoints or
  secrets are ever committed.
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).
- Licence: code under the [MIT License](LICENSE) (decided 2026-10-12, memo D03).
  Datasets and model weights keep their own licences and are never in this
  repository.
