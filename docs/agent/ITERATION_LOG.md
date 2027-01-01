# Iteration log

Append-only, newest at the bottom. One entry per iteration:

```markdown
## Iteration N: YYYY-MM-DD
- Stage / item: S0x, <task>
- Did: <what changed, files>
- Verified: ruff check, ruff format --check, pytest (<n> passed); CI <status>
- Commit: <short sha>
- Next: <next agent action>
- Needs the team: <items added to the queue, or "nothing new">
```

## Iteration 1: 2026-10-12
- Stage / item: S00, repository health and loop setup.
- Did: found that the unanchored `data/` rule in `.gitignore` had kept
  `src/medcompress/data/` and `configs/data/` out of the scaffold commit, so CI
  failed on import. Anchored the rule, restored the data package stubs (`base`,
  `manifests`, `splits`, `masks`, `dedup`, `probes`, with `format_probe_question`
  implemented) and the seven candidate dataset configs, and added
  `tests/test_data.py` (probe formatting and ignore-rule guards). CI now also runs on
  pushes to `research-loop`. Wrote the control documents: `docs/FINAL_GOAL.md`,
  `docs/agent/`, `docs/stages/S00-S12`, `docs/runs/`, `docs/results/`,
  `docs/decisions/`, `docs/README.md`.
- Verified: ruff check, ruff format --check, pytest (all passed locally).
- Commit: see `git log` on `research-loop`.
- Next: S01 D01 memo (model pair), then D02, D03; S02 statistics in parallel.
- Needs the team: review and open the pull request into `main`; licence (the
  repository is already public).

## Iteration 2: 2026-10-12
- Stage / item: S01, D03 licence memo (D01 was first in line but needs Hugging Face
  pages, which were unreachable from this session).
- Did: wrote `docs/decisions/D03_licence.md` (MIT vs Apache-2.0 vs BSD-3-Clause,
  evidence from opensource.org and apache.org, recommendation MIT unless a patent
  grant or institutional policy calls for Apache-2.0); linked it in
  `docs/decisions/README.md`; added `tests/test_docs.py` (memo index links resolve,
  every memo is indexed and has Question / Options / Recommendation / Risks).
  Noted that CI on `main` is red because the import fix lives only on
  `research-loop`.
- Verified: ruff check, ruff format --check, pytest (306 passed).
- Commit: see `git log` on `research-loop`.
- Next: D01 memo (or a fact-collection script and run card if hub pages stay
  unreachable), then D02; S02 statistics in parallel.
- Needs the team: answer D03; merge `research-loop` into `main` to fix CI there.


## Iteration 3: 2026-10-12 (interactive session, requested by Soheil)
- Stage / item: S01 and new stage S05b, student selection protocol.
- Did: researched current small open vision-language models and verified 10
  candidates plus 5 reserves from their Hugging Face API records and configs
  (size, vision encoder, connector, language model, tokenizer, licence). Wrote
  `docs/decisions/D05_student_selection.md` (10 -> 5 -> 3 -> 1 successive halving
  on the validation split, gates, score, fairness controls, tokenizer rule options),
  `docs/stages/S05b_student_selection.md`, `configs/student_selection.yaml`, verified
  configs for the 10 candidates in `configs/models/`, and
  `tests/test_student_selection.py`. Candidate configs may now carry a source and
  licence when `verified_on` and `verified_from` are set (test updated). D01 is now
  teacher only; S04, S05, S06, the run queue, FINAL_GOAL and the experiment plan
  reference the selection.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: D01 teacher memo, then D02; S02 statistics in parallel.
- Needs the team: answer D05 (Q2, Q3 now; Q1 after D01).

## Iteration 4: 2026-10-12 (interactive)
- Stage / item: inbox, D05 answers and run mode.
- Did: recorded the D05 answers (students only from the teacher's family, keep
  size, weights 0.4 / 0.3 / 0.3) in D05, `configs/student_selection.yaml`, the
  inbox and the decisions log. The scheduled weekday run was removed at the team's
  request; `docs/agent/PROTOCOL.md` now describes back-to-back interactive
  iterations.
- Verified: pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: D01 teacher memo; then fix the student pool from the teacher's family.
- Needs the team: nothing new.

## Iteration 5: 2026-10-12 (interactive)
- Stage / item: S01, D01 teacher memo.
- Did: wrote `docs/decisions/D01_teacher.md` comparing five teachers. Verified that the
  SimulaMet Kvasir-VQA-x1 LoRA was trained on Qwen2.5-VL-7B-Instruct with the train
  file only (`args.json`), and compared tokenizer file hashes of the teacher and the
  Qwen-family student candidates. Filled verified facts into the two Qwen teacher
  configs.
- Verified: pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: team decides D01; then fix the student pool from the teacher's family.
- Needs the team: D01.

## Iteration 6: 2026-10-12 (interactive)
- Stage / item: S01, D01 decision and the final student pool.
- Did: recorded D01 = T1 (Qwen2.5-VL-7B + Kvasir-VQA-x1 LoRA, revisions pinned; the
  teacher config is `DECIDED`; optional Qwen3-VL-8B teacher check added to
  FINAL_GOAL as not required). Applied the teacher-family rule: four candidates
  dropped (other tokenizers), four Qwen-family architectures added after checking
  their hub records and tokenizer hashes (LLaVA-OneVision-1.5-4B, MedVLM-R1,
  SAIL-VL2-2B, LLaVA-OneVision-0.5B); reserves replaced with Qwen-family models.
  Tests now allow `DECIDED` configs with provenance and a pinned revision, and
  check that every candidate shares the teacher's tokenizer family.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: D02 datasets memo; then S02.
- Needs the team: D03 (licence), D02 once written.

## Iteration 7: 2026-10-12 (interactive)
- Stage / item: S01, D02 datasets memo.
- Did: wrote `docs/decisions/D02_datasets.md` (Kvasir-VQA-x1 split sizes and licence,
  Kvasir-VQA, Kvasir-SEG terms, Colon-X, EndoBench, and the retinal sets IDRiD,
  EyeVQA, FundusGround as a later second domain). Key points: the teacher saw the
  whole train file, so validation should come from the official test split; no
  patient IDs anywhere, so fingerprint deduplication is required; Kvasir-SEG masks
  must be matched to VQA images by fingerprint. Filled verified facts into the data
  configs.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: team answers D02; then S02 statistics.
- Needs the team: D02 (five questions), D03.

## Iteration 8: 2026-10-12 (interactive)
- Stage / item: S01, applying D02 and D03.
- Did: recorded D02 (endoscopy; Kvasir-VQA-x1 main QA with validation and test from
  the official test split; Kvasir-SEG masks; EndoBench external, terms to verify;
  retinal later) and D03 (MIT). Added `LICENSE`, the licence in `pyproject.toml`,
  `CITATION.cff` and `README.md`; set the endoscopy domain, Kvasir-VQA-x1 and
  Kvasir-SEG configs to `DECIDED` and pointed `configs/base.yaml` at them.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: S02, starting with `evaluation/statistics.py`.
- Needs the team: dataset-access confirmations; optional full names for the
  copyright line.

## Iteration 9: 2026-10-12 (interactive)
- Stage / item: S02, `evaluation/statistics.py`.
- Did: implemented paired and single-model bootstrap CIs (images resampled jointly,
  undefined resamples dropped), McNemar (exact binomial below 25 discordant pairs,
  chi-square with continuity correction above), Holm step-down, seed mean/SD, and
  Kendall's tau with a joint-image bootstrap for H4. `aggregate_results` stays a
  stub. New `tests/test_statistics.py` (16 tests).
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: S02 metric modules (`clinical`, `small_findings`, `rare_findings`).
- Needs the team: nothing new.

## Iteration 10: 2026-10-12 (interactive)
- Stage / item: S02, metric modules.
- Did: implemented `evaluation/clinical.py` (yes/no parser: answer must start with the
  word yes or no; per-finding sensitivity and specificity; macro-F1 leaving out
  undefined findings; accuracy; unparseable answers count as errors),
  `small_findings.py` (recall per lesion-size stratum, stratum 0 = primary
  endpoint), `rare_findings.py` (pooled or mean-per-finding recall per prevalence
  group), `calibration.py` (equal-width ECE, Brier, risk-coverage, discrete AURC) and
  the pure parts of `image_reliance.py` (flip rate, lesion-mask effect). The parsing
  and pooling rules are proposals for the pre-registration. New
  `tests/test_metrics.py` (18 tests).
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: `evaluation/language.py` and `hallucination.py`.
- Needs the team: nothing new.

## Iteration 11: 2026-10-12 (interactive)
- Stage / item: S02, `evaluation/language.py` and `hallucination.py`.
- Did: answer normalisation (multi-value answers compared as sorted lists), exact
  match, token F1, answer length; rule-based finding polarity (whole-word mention,
  negation cue within four words in the same clause) and hallucination / omission /
  negation classification with per-type rates. New `tests/test_text_metrics.py`.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: data pure functions (`probes.build_probes`, `splits`, `masks`, `dedup`).
- Needs the team: nothing new.

## Iteration 12: 2026-10-12 (interactive)
- Stage / item: S02, `data/probes.build_probes` and `data/splits.py`.
- Did: probes for every labelled (sample, finding) pair; splits grouped by patient,
  falling back to the image (Kvasir has no patient IDs), deterministic for a seed
  and independent of input order (used to halve the official test split into
  validation and test); disjointness check; nested, finding-stratified calibration
  subsets of distinct training images; split fingerprint. New
  `tests/test_splits_probes.py`.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: `data/masks.py`, `data/dedup.py`, `data/manifests.py`.
- Needs the team: nothing new.

## Iteration 13: 2026-10-12 (interactive)
- Stage / item: S02, `data/masks.py`, `data/dedup.py`, `data/manifests.py`.
- Did: mask loading, lesion area, frozen quartile strata, area-matched control region
  (the lesion's own shape moved to a non-overlapping place, least-overlap fallback);
  64-bit dHash fingerprints with vectorised Hamming search for near-duplicates
  (also used to link Kvasir-SEG masks to Kvasir-VQA-x1 images); SHA-256 manifests
  that refuse to be written inside the repository and verify files later. Pillow
  added to the light requirements (it was already installed through matplotlib).
  New `tests/test_masks_dedup_manifests.py` (synthetic images in a temp dir).
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: clinical-criterion pure parts (`load_finding_weights`, `compute_weights`,
  `delta`, `aggregate_importance`).
- Needs the team: nothing new.

## Iteration 14: 2026-10-12 (interactive)
- Stage / item: S02, clinical-criterion arithmetic.
- Did: `load_finding_weights` (refuses an unfrozen or incomplete table),
  `load_tier_multipliers`, `compute_weights` (clinical / uniform / rarity-only,
  recomputes and checks `final_weight` against the formula, optional `sum_to_n`
  normalisation), `delta` (correct-answer log-probability drop; KL over the
  renormalised yes/no pair), `aggregate_importance` (optional clipping of negative
  Delta), and deterministic ascending `rank` with ties broken by unit ID. The three
  open points of the criterion are now parameters to fix in the pre-registration.
  New `tests/test_clinical_criterion.py`.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: `budgets.py` budget search.
- Needs the team: nothing new.

## Iteration 15: 2026-10-12 (interactive)
- Stage / item: S02, `budgets.py`.
- Did: budget metric lookup, absolute targets (placeholders refused), two-sided
  tolerance check (an arm far below the target is not matched), and a bisection over
  the removal prefix that needs about log2(n) + 2 real measurements. The model
  plumbing of `search_matched_budget` stays for S04/S09. New `tests/test_budgets.py`
  with mocked footprints.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: results-tree validation and `aggregate_results` (S02's last block).
- Needs the team: nothing new.

## Iteration 16: 2026-10-12 (interactive)
- Stage / item: S02, results-tree reader and validation.
- Did: new `evaluation/aggregate.py`: classifies every CSV under `results/` by its
  path (runs, comparisons, selection rounds, data summary, smoke tests), checks the
  schema, known experiment IDs and variants, budgets, seeds, CI order and that rows
  match their folder; loads all rows and summarises them over seeds (mean, sample
  SD, min, max; single-seed CIs carried over). `tests/test_results.py` validates the
  committed tree (the check the run cards ask for) and synthetic good and bad trees.
  `results/README.md` documents the extra folders and where paired comparisons are
  computed. Budget-tolerance checking over results waits for frozen budgets.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: comparison step (paired differences and p-values from per-image outcomes)
  and the LaTeX table writers.
- Needs the team: nothing new.

## Iteration 17: 2026-10-12 (interactive)
- Stage / item: S02, paired comparisons.
- Did: `paired_bootstrap_test` (difference, CI and a two-sided bootstrap p-value) in
  `statistics.py`; new `evaluation/comparisons.py` with seed averaging of per-image
  outcomes, the "best of E5/E6" pick on validation scores (ties by name), comparison
  rows (`diff:<metric>`, `p:<metric>`) and Holm rows for the two primary endpoints.
  The rows pass the results validator. New `tests/test_comparisons.py`.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: LaTeX tables, `numbers.tex` and the `aggregate_results` entry point.
- Needs the team: nothing new.

## Iteration 18: 2026-10-12 (interactive)
- Stage / item: S02, paper tables and the aggregation entry point.
- Did: new `evaluation/report.py` writing T1 (data), T2 (main), T3 (primary), T4
  (ablations), T5 (efficiency) and T6 (external) as booktabs tables with a
  "generated, do not edit" header, `--` where results are missing, and
  `numbers.tex` with a letters-only macro for every summarised number and CI bound.
  `aggregate_results` now validates and loads `results/`, writes
  `results/summary/{all_rows,by_arm}.csv` and the tables; `scripts/08_aggregate_results.py`
  gained `--tables-dir` (default `paper/tables`, relative to the working directory).
  New `tests/test_report.py`; the script test now checks real outputs.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: figures (F1-F5), the verdicts file, and wiring the paper to the generated
  tables with a test against hand-typed numbers.
- Needs the team: nothing new.

## Iteration 19: 2026-10-12 (interactive)
- Stage / item: S02, figures F1-F5, verdicts, and the full aggregation step.
- Did: new `evaluation/figures.py` (F1 headline vs hidden damage, F2 change vs E2
  heatmap, F3 budget curves, F4 rank order, F5 mask audit; three family colours
  checked with the palette validator for colour-blind separation, direct labels on
  every point, diverging blue/red for F2, placeholders when results are missing) and
  `evaluation/verdicts.py` (H1-H4 rules over comparison rows, written to
  `docs/results/VERDICTS.md`; the rules are a proposal for the pre-registration).
  `aggregate_results` and `scripts/08_aggregate_results.py` now write summaries,
  tables, figures and verdicts. Rendered the figures from a synthetic summary and
  checked them by eye (rank axes now use whole numbers). New
  `tests/test_figures_verdicts.py`; fixed a test that wrote into the repository.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: wire `paper/sections/05_results.tex` to the generated files and add the
  test against hand-typed numbers (last S02 item).
- Needs the team: nothing new.

## Iteration 20: 2026-10-12 (interactive)
- Stage / item: S02, paper wiring (last S02 item).
- Did: `paper/sections/05_results.tex` now inputs the generated tables and figures;
  `paper/main.tex` inputs `tables/numbers.tex`; the data table in the setup section
  is generated. Ran `scripts/08_aggregate_results.py` from the repository root and
  committed its placeholder outputs (tables, figures, `results/summary/`,
  `docs/results/VERDICTS.md`). The paper compiles with latexmk (9 pages). New
  `tests/test_paper.py`: no hand-typed decimals or percentages in the abstract,
  results, discussion or conclusion; every input and figure exists; committed
  generated files match a fresh aggregation run.
- Verified: ruff check, ruff format --check, pytest (all passed); latexmk -pdf OK.
- Commit: see `git log` on `research-loop`.
- Next: S03 data pipeline (Kvasir-VQA-x1 and Kvasir-SEG readers, preparation
  script, run card RC-D1).
- Needs the team: nothing new.

## Iteration 21: 2026-10-12 (interactive)
- Stage / item: S03, dataset readers.
- Did: new `data/kvasir.py`: the local layout (images by `img_id` plus train/test
  JSONL, as the dataset card describes the join with Kvasir-VQA), a Kvasir-VQA-x1
  reader producing `VQASample` records with stable sample IDs and per-image finding
  labels derived from the source questions by configurable rules, a Kvasir-SEG
  reader, and fingerprint linking of Kvasir-SEG masks to VQA images (ties reported
  as ambiguous). `load_dataset` dispatches to the reader. The label-rule values in
  `configs/data/kvasir_vqa_x1.yaml` stay empty until RC-D1 reports the answer counts.
  New `tests/test_kvasir.py` on a synthetic layout.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: `scripts/prepare_data.py` and run card RC-D1.
- Needs the team: nothing new.

## Iteration 22: 2026-10-12 (interactive)
- Stage / item: S03, data preparation and RC-D1.
- Did: new `data/prepare.py` and `scripts/prepare_data.py` (`export` downloads the
  Kvasir-VQA images and Kvasir-VQA-x1 rows as the dataset card describes; `prepare`
  halves the official test split by image, drops near-duplicates of training images,
  links Kvasir-SEG masks, computes the size-stratum thresholds on training images
  and writes splits, exclusions, mask links and manifests outside the repository,
  plus only aggregate counts to `results/data/summary.csv`, including answer-value
  counts to fill the label rules). Run card `docs/runs/RC-D1_data_preparation.md`
  (CPU Kaggle session; proposed split seed and thresholds). End-to-end test on a
  synthetic layout.
- Verified: ruff check, ruff format --check, pytest (all passed).
- Commit: see `git log` on `research-loop`.
- Next: S04 model loading for the teacher and the ten students (CPU tests on tiny
  random models), and the RC-M1 smoke-test card; S12 method and related-work drafts.
- Needs the team: run RC-D1 (Farzan) and commit `results/data/summary.csv`.

## Iteration 23: 2026-10-12 (interactive)
- Stage / item: S04, unit enumeration and removal surgery; S12, method draft.
- Did: new `compression/pruning/surgery.py` (find the language decoder stack,
  remove layers with re-indexing, remove GQA groups, remove MLP channels, and the
  matching ablation context managers for skipping a layer, zeroing a group and
  zeroing channels). `units.py` now enumerates layers, GQA groups and MLP channel
  groups with channel ranges, and `validate_removal_set` checks the removal rules.
  `apply.py` removes units physically (groups and channels first, then layers) and
  verifies the parameter drop. New `tests/test_surgery.py` on tiny random Qwen2,
  Qwen3 and Qwen2.5-VL models: ablation gives the same logits as physical removal,
  the parameter drop equals the sum of the unit sizes, and generation still works
  after mixed removal. `heavy` pytest marker registered. `paper/sections/03_method.tex`
  rewritten; appendix section on student selection added; bibliography entries for
  successive halving, Hyperband and Wanda added from the arXiv abstract pages
  (venue and page fields still marked TODO).
- Verified: ruff check, ruff format --check, pytest (503 passed), latexmk -pdf with
  no undefined references.
- Commit: see `git log` on `research-loop`.
- Next: S04 model loading (`models/loading.py`), the wrapper with yes/no scoring,
  and the RC-M1 smoke-test card.
- Needs the team: nothing new.

## Iteration 24: 2026-10-12 (interactive)
- Stage / item: S04, model loading, wrapper, smoke test, pruned checkpoints.
- Did: `models/loading.py` (ModelSpec from the configs, refusal of unpinned or
  still-candidate models, opt-in for families that ship their own code, bitsandbytes
  option, adapter loading), `models/hf.py` (`HFVLMWrapper`: chat-template inputs with
  left padding, one-forward-pass yes/no scoring, greedy generation with top-k
  log-probabilities and the stop token kept, unit listing, parameter count),
  `models/tokens.py` (yes/no answer tokens, tokenizer fingerprint), `models/smoke.py`
  and `scripts/smoke_models.py` (RC-M1 measurements), and
  `compression/pruning/checkpoint.py` (a pruned model is saved as weights plus a
  manifest of removal steps and reloaded by replaying them on the base model, because
  per-layer shapes cannot be described by one config). Tests build a tiny offline
  Qwen2.5-VL with the real processor classes and a word-level tokenizer.
  Two bugs found by the tests and fixed: the tokenizer fingerprint changed after the
  first padded call (padding settings are now excluded), and an adapter saved with
  older module names left every language-model LoRA module untrained with the
  installed peft and transformers (loading now remaps the keys and fails if any
  language-model adapter module stays at zero). Library versions the code was tested
  with are pinned in `requirements/train.txt` and `pyproject.toml`.
  Run card `docs/runs/RC-M1_model_smoke_test.md` written with pass criteria fixed
  before the run.
- Verified: ruff check, ruff format, pytest (542 passed before the checkpoint test,
  all passed after).
- Commit: see `git log` on `research-loop`.
- Next: S05: teacher-output cache (`teacher_cache.py`), image-reliance check script
  for Gate 1, D04 memo; then the student-selection runner (S05b).
- Needs the team: run RC-M1 (Soheil) and commit `results/smoke/RC-M1.csv`.

## Iteration 25: 2026-10-12 (interactive)
- Stage / item: S05, teacher cache and Gate 1 tooling.
- Did: `models/teacher_cache.py` implemented (sharded `.npz` files written atomically,
  resumable, settings recorded in `metadata.json` and checked on resume, `manifest.json`
  with shard checksums and a manifest hash for the run card, loader that verifies the
  checksums); `data/prepared.py` (rebuilds the validation / training sample lists from
  the private RC-D1 outputs); `evaluation/image_reliance.py` implemented (blank image,
  lesion mask and area-matched random-region control, opposite-label image, balanced
  accuracy, lesion-mask effect with a paired bootstrap CI, Gate 1 verdict, stage entry
  point); `utils/io.upsert_results` so a re-run replaces its rows; stages now stop with
  exit code 4 and a message while a needed setting is still `TODO`. RC-D1 now also
  records answer-length percentiles (to set `max_new_tokens`). New config keys:
  `paths.private_root`, `inputs.image_longest_side`, `image_reliance_check.gate1/fill/
  mask_findings`. Decision memo D04 (Gate 1 thresholds, grey fill, cache `top_k`) and run
  card RC-E0a (blocked until D04, RC-D1, RC-M1 and the image size are done).
  Tests use a deterministic image-reliant fake model and a blind one, so the stress
  tests and the verdict are checked on known answers.
- Verified: ruff check, ruff format, pytest (571 passed).
- Commit: see `git log` on `research-loop`.
- Next: ask the team for D04; evaluation runner for E0 validation metrics (RC-E0b);
  student-selection runner (S05b).
- Needs the team: D04 answers.

## Iteration 26: 2026-10-12 (interactive)
- Stage / item: S06 prerequisites, training core; D04 recorded.
- Did: D04 answered in the session (moderate Gate 1 rule, flat mid-grey fill 128,
  cache `top_k` 20) and written into `configs/experiments/E0.yaml`, the D04 memo, the
  decisions log and run card RC-E0a. New: `compression/lora.py` (LoRA on decoder
  attention and MLP projections only, save, merge), `compression/distillation/batching.py`
  (prompt once, left-padded batches with right-aligned answer targets and top-k),
  `losses.py` (answer cross-entropy, KL on the teacher's cached top-k with temperature,
  weighted sum) and `offline_kd.py` (one trainer for E1, E2 and recovery: seeded order,
  gradient accumulation, fp16 base with fp32 adapters and a gradient scaler on CUDA,
  one forward pass when teacher and ground-truth answers are token-identical, stage
  entry point that saves the adapter and upserts training rows). `HFVLMWrapper.stop_token_id()`.
  Shared tiny offline model moved to `tests/tiny_vlm.py`. Method section now states the
  loss (Eq. `eq:loss`). Training hyper-parameters stay `TODO` and the stage exits with
  code 4 naming them.
  Two issues found by the tests: with `mode: sft` an unset `kd_temperature` crashed
  the parser (now ignored without a teacher), and a randomly initialised model has
  almost flat logits, so the tests widen the output layer of the tiny model; this
  limit comes from the stand-in model, not the trainer.
- Verified: ruff check, ruff format, pytest (619 passed), paper builds.
- Commit: see `git log` on `research-loop`.
- Next: evaluation runner and run card RC-E0b (S05), then the student-selection runner
  (S05b).
- Needs the team: nothing new.

## Iteration 27: 2026-10-12 (interactive)
- Stage / item: S05, evaluation runner and run card RC-E0b.
- Did: `evaluation/probe_suites.py` (overall accuracy, macro-F1 and per-finding
  sensitivity / specificity with bootstrap CIs, recall by lesion-size stratum, rare-finding
  recall by prevalence group, ECE / Brier / AURC from the yes/no scores),
  `evaluation/free_text.py` (seeded QA-row sample, language metrics, hallucination /
  omission / negation rates) and `evaluation/runner.py` (`run_evaluation`: settings
  check that names every open value per enabled suite, model loading for E0 and E1/E2,
  per-probe outcomes saved under `output_root` for paired comparisons, rows upserted
  into `metrics.csv`; the test split is refused until the pre-registration is frozen).
  `scripts/06_evaluate.py` now stops with exit code 4 while settings are open. Shared
  Gate 1 / audit settings moved from `E0.yaml` to `base.yaml`; new evaluation keys
  (`split`, `max_new_tokens`, `generation_samples`, `rare_finding_pooling`). The metric
  definitions as implemented are listed in `docs/preregistration.md` section 6 as
  proposals. Run card RC-E0b (teacher cache on the training split, resumable over
  several sessions, plus E0 validation metrics) written and blocked. The caching stage
  now prints the cache manifest hash.
  Problems found by the tests: the clinical suite and the mask audit both wrote a metric
  called `n_probes` (renamed, and writing the same name twice now raises an error), and
  my first hand-computed expectations for recall by group were wrong (the code was right).
- Verified: ruff check, ruff format, pytest (643 passed).
- Commit: see `git log` on `research-loop`.
- Next: S05b student-selection runner and ranking (`scripts/select_student.py`), run
  cards RC-S0 to RC-S3.
- Needs the team: nothing new.

## Iteration 28: 2026-10-12 (interactive)
- Stage / item: S05b, student-selection runner, ranking and run cards.
- Did: `selection/ranking.py` (score S of D05: macro-F1, small-finding recall and image
  reliance, min-max scaled within the round across candidates that passed their gates;
  paired bootstrap over validation images with the same draws for every candidate, so the
  interval of the gap between neighbouring ranks reflects the paired design; advance by
  point estimate; one or several seeds per candidate), `selection/rounds.py` (R0
  feasibility: fp16 load, 20 synthetic probes, visual tokens, one LoRA step, gate G1 that
  cannot pass without CUDA; R1 zero-shot then the same short LoRA run on the same rows,
  blank-image gate G2; R2/R3 distillation from the cached teacher answers with a
  tokenizer-match check of at least 99 % that is recorded as a gate failure rather than an
  error; a candidate that cannot load in R0 is recorded as a G1 failure) and
  `selection/driver.py` (gates from the metrics files, tie-break on Round 0 fp16 peak
  memory, `ranking.csv`, `docs/results/SELECTION.md` from committed CSVs only).
  `scripts/select_student.py` (`--round`, `--rank`, `--report`, `--list`; exit code 4
  while settings are open). The evaluation runner now returns per-probe answers
  (`evaluate_model`, blank-image and mask-audit suites) so selection rounds and E0 share
  one scoring path. Run cards RC-S0 to RC-S3 written and blocked. Design note: the
  per-probe answers are never committed, so one person collects them to rank; the report
  step is separate because it needs only the committed CSVs.
  Problems found while writing it: the derived training length of R1/R2 was rejected as
  an open `training.steps` (now pre-filled and replaced from `compute_unit_b`); an
  undefined value (a failed LoRA step has no loss) would have broken the results schema
  (left out); the first test of the waiting rule hit the missing-gate-row error before the
  missing-file one, which is the better order, so the test now checks both.
- Verified: ruff check, ruff format, pytest.
- Commit: see `git log` on `research-loop`.
- Next: D06 recipe memo (training hyper-parameters, calibration bins, bootstrap
  resamples, image size, token budget), then S06 run cards and recovery code.
- Needs the team: nothing new (RC-S0 follows RC-M1).

## Iteration 29: 2026-10-12 (interactive)
- Stage / item: S09, pruning criteria and the scoring stage (stage 04).
- Did: `pruning/scoring.py` (exact unit ablation by hooks, which equals physical removal;
  first-order estimates from one gate per unit, so one backward pass scores every unit;
  loss scaling for fp16; probe objectives with coefficients w_c / n_c), `criteria/common.py`
  (weights of a unit, removal order with the tie rule, `feasible_sequence`, `removal_set`,
  score files) and all six criteria: magnitude (L1 of the unit's weights), activation
  (Wanda-style, sum of |W| times the input norm), Taylor (answer cross-entropy, one backward
  pass per row), output similarity (Khan et al.: one minus the mean cosine of the answer
  embeddings with the layer ablated), random (seeded by unit id) and clinical (exact, first
  order or mixed per unit type). `pruning/stage.py` runs stage 04: it resolves the
  `*_by_variant` tables (`config.apply_variant`), checks the settings, loads the E2 student
  (adapter merged), draws the nested calibration images from the training split, writes
  `unit_scores.csv` without a budget (the scores are shared by B1 to B3) and a settings file,
  and reuses the file when the settings are unchanged. `HFVLMWrapper.yes_no_logprobs` returns
  the yes/no log-probabilities with gradients; `forward_answer_logits` is public.
  Config: `mask_audit.fill` is 128 (D04); new open keys `pruning.removal.score_normalisation`
  and `pruning.removal.protected_layers.{first,last}` (for D07); E6 names the sentence encoder
  (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0, revision read from the hub today).
  Checks on the tiny model: a zero gate equals ablation equals physical removal; the gate
  gradient equals a finite difference and, for a channel group, the Taylor term of its
  down-projection weights; the first-order estimate follows exact ablation (correlation above
  0.9 for channel groups).
  Cost note for D07: exact ablation of about 3200 units on about 700 probes would take about
  80 h on a T4 (estimate, from 0.12 s per probe), so the memo proposes exact for layers and
  KV groups and first-order for channel groups (about 3 h); the numbers are estimates until
  RC-M1 reports the scoring time per probe.
  Problems found by the tests: the settings file stored unit types as a tuple and compared
  unequal to its JSON form, so the reuse check never matched; the config helper of the tests
  rewrote the weight table that a test had just written; an unneeded channel-group size
  (`TODO`) was validated for the layers-only variant of A6.
- Verified: ruff check, ruff format, pytest (755 passed).
- Commit: see `git log` on `research-loop`.
- Next: recovery (`run_prune_and_recover`), matched-budget search, efficiency measurement,
  then the D06 and D07 memos.
- Needs the team: nothing new.

## Iteration 30: 2026-10-12 (interactive)
- Stage / item: S09, matched-budget search, shared recovery and efficiency measurement.
- Did: `evaluation/efficiency.py` (measurement protocol from `budgets.measurement`, timing
  samples as named ids or a seeded draw of validation images, one sweep that gives the cold
  latency, the warm latency, the throughput, the peak memory and, where the GPU reports power,
  the energy; parameters, state bytes and file size; stage 07 writes `efficiency.csv` and
  `efficiency_setup.json`). `budgets.py` (`search_matched_budget`: the feasible prefix of the
  removal order is bisected with the **measured** footprint of a freshly loaded model after
  physical removal; `BudgetSearch` records the trace and whether the result is inside the
  tolerance band; `budget_spec_for_run` refuses placeholders; the reference is read from the
  efficiency file of E2). `compression/recovery.py` (`RemovalSettings`, `plan_removal` with the
  protected layers, `run_recovery` = the shared LoRA + offline KD recipe with the data subset
  drawn from the seed alone and the adapter merged afterwards, `run_prune_and_recover` which
  saves the pruned model through the manifest format and writes `removal.json`,
  `budget_search.csv` and the numbers of the run). `load_run_model` now reloads the pruned
  arms (E5-E7, A1-A6) by loading E2 of the same seed and replaying the manifest.
  Config: `budgets.measurement` lost `image_resolution` and `prompt_length_tokens` (the image
  side is the global input and the prompts are the real questions of the timing samples); the
  outputs of E5-E7 list what the stages write (the mask audit is part of stage 06, so the
  `mask_audit.csv` entry of E7 was wrong and is gone).
  Checks on the tiny model: the stage removes units until the measured parameter count meets a
  fraction of the full model, recovers, saves, and the runner reloads it with the same
  parameter count; a budget the units cannot reach is an error; a unit step that overshoots
  the band is reported as outside the tolerance (the memo must size the tolerance to the
  largest unit step); settings that are open are listed together.
- Verified: ruff check, ruff format, pytest (780 passed).
- Commit: see `git log` on `research-loop`.
- Next: D06 and D07 memos (ask the team), then run card RC-G2.
- Needs the team: nothing new yet (the memos will ask).


## Iteration 31: 2026-10-12 (interactive)
- Stage / item: S09, D06 and D07 memos; applying the answered settings.
- Did: D06 (training recipe, recovery recipe, evaluation numbers) answered by Soheil with every
  recommendation accepted and written to `configs/training.yaml`, `configs/recovery.yaml` and
  `configs/base.yaml` (`steps` and `data_subset` stay open until the selection freeze, because
  they follow from the speed that RC-S0 measures). D07 (pruning settings) is partly answered:
  score per parameter, protected layers (first 2, last 1, every arm), channel groups of 128,
  128 calibration images, one-shot removal then recovery, one negative per positive, signed
  effects, probe batch 4 are in `configs/pruning.yaml` and `configs/experiments/E7.yaml`. Still
  open: how a unit is switched off while it is scored (waits for the T4 speed from RC-M1) and
  the budget section. The user asked what is run where and what it costs; the answer (nothing
  heavy in the agent session, all GPU work as run cards for the team) is in
  `docs/decisions_log.md`.
  Code: `config.collect_open_settings` merges the "settings still open" messages of several
  readers; criteria have a `check_settings` hook (clinical probe settings, the embedder and the
  token budget of output similarity); stage 04 now checks settings, criterion and image side
  together before any model is loaded (the image side is not needed when the scores of the same
  settings exist and are reused); recovery uses the shared helper.
  Tests: the stage and script tests expect the keys that are really still open
  (`pruning.clinical.ablation_method`, `inputs.image_longest_side`, `evaluation.max_new_tokens`
  for E6, the budget and training-length keys for stage 05).
- Verified: ruff check, ruff format, pytest (785 passed).
- Commit: see `git log` on `research-loop`.
- Next: ask the scoring-method question of D07 again in plain words, then the budget section;
  run cards RC-B0 and RC-G2.
- Needs the team: D07 section 1 and section 4 (asked in the session).

## Iteration 32: 2026-10-12 (interactive)
- Stage / item: S09 budgets, S05b student choice.
- Did: wrote the accepted budget settings to `configs/budgets.yaml` (metric `peak_memory`,
  tolerance 0.03, batch 1, 3 warm-up and 5 timed passes, 32 validation images); the timing
  hardware, `max_new_tokens` and B1 to B3 stay open. Answered Soheil's questions: the repo
  has only been run on a tiny fake model on CPU, no real data or model was downloaded here;
  the order 1 to 10 in D05 is a list order, not a ranking. After his question about whether the
  ten-model selection is needed for a paper about compression, wrote a proposed amendment in
  D05 (one student, Qwen2.5-VL-3B, Round 0 and image checks, Qwen3-VL-2B as the named fallback,
  no ranking). It is a proposal until Soheil confirms it; no selection code was removed.
  The stage and script tests expect the keys that are still open.
- Verified: ruff check, ruff format, pytest (785 passed).
- Commit: see `git log` on `research-loop`.
- Next: apply the D05 amendment after the yes; run cards RC-B0 and RC-G2; quantization (S08).
- Needs the team: confirm or reject the D05 amendment (Soheil); tell Amir and Farzan.

## Iteration 33: 2026-10-12 (interactive)
- Stage / item: S06, run cards for the student baselines and the budget reference.
- Did: `evaluation/efficiency.py` gained `state_bytes_by_part` (decoder layers, vision side,
  everything else; the parts add up to the state bytes) and the benchmark stage writes the
  three numbers next to the others, so that the E2 reference shows how much of the footprint
  pruning can reach (tested on the tiny model: removing a layer lowers only the decoder part,
  by exactly that layer's bytes). Run cards **RC-E1**, **RC-E2** and **RC-B0** written and
  queued as blocked (student choice, training length, RC-D1, open settings, RC-E0b). RC-E2
  tells the person to compare the cache manifest hash with the logged one, because training
  checks the shards against the cache's own manifest but not against the logged hash. RC-B0
  measures the E2 peak memory twice in fresh processes, because the budget metric is only
  usable if it repeats within the 3 % tolerance. D05 amendment: added that the image-use
  checks also run on the trained E1/E2 students, and that training several students would not
  show that the choice of student matters (that is a separate question for the team).
  S06 tasks ticked: recipe memo, efficiency stage, run cards.
  Run card **RC-G2** (Gate 2 pilot: E5 with three criteria, E6 and E7 at B2, seed 0, validation
  only) written and queued as blocked (RC-E2, RC-B0, the scoring method of D07 section 1, the
  finding weights).
- Verified: ruff check, ruff format, pytest (786 passed).
- Commit: see `git log` on `research-loop`.
- Next: the quantization stage (S08); the pre-registration draft (S07); the D05 amendment once
  Soheil answers ("pick one" or "tournament").
- Needs the team: unchanged (D05 amendment; RC-D1; RC-M1).

## Iteration 34: 2026-10-12 (interactive)
- Stage / item: S05b, applying the D05 amendment.
- Did: Soheil accepted "pick one student". Qwen2.5-VL-3B is named in `configs/base.yaml`
  (`components.student`) and `configs/training.yaml` (`model.config`); its status stays
  `CANDIDATE` until RC-S0 has passed, then the revision is pinned. Qwen3-VL-2B is the named
  fallback and the optional second student. `configs/student_selection.yaml`, D05, the plan,
  stage S05b and the decisions log carry the amendment; RC-S0 covers the two models only;
  RC-S1 to RC-S3 are kept as "not used". Explained to Soheil in plain terms what the training
  and the distillation are and where the image tests sit (the image-use test is part of every
  round of the full protocol and runs on the trained student under the amendment).
- Verified: ruff check, ruff format, pytest (786 passed).
- Commit: see `git log` on `research-loop`.
- Next: quantization stage (S08) and the pre-registration draft (S07); after RC-M1 and RC-S0 the
  image side, the G2 threshold and the training length.
- Needs the team: tell Amir and Farzan about the amendment (Soheil); RC-D1 (Farzan); RC-M1 (Soheil).

## Iteration 35: 2026-10-12 (interactive)
- Stage / item: bug hunt across the pipeline (requested by Soheil), part 1: evaluation and
  statistics.
- Did: (1) **Validation and test rows overwrote each other.** The evaluation stage wrote both
  splits to the same `metrics.csv` with the same metric names, so a test pass replaced the
  validation rows that Gate 2 and the "best of E5/E6" choice are read from, and the aggregation
  would have averaged the two. The test split now goes to `metrics_test.csv` and
  `outcomes_test.npz` (`RUN_FILES_BY_SPLIT` in `evaluation/runner.py`); the aggregation adds a
  `split` column from the file name, summarises the splits apart, and builds the paper tables,
  figures, `numbers.tex` and the verdicts from test-split and split-free rows only
  (`aggregate.paper_rows`). `results/README.md` documents it. (2) **Confidence intervals resampled
  probes, not images.** Every image gives one probe per finding, so the probes of an image are
  not independent and the intervals of accuracy, macro-F1, small-finding recall and the
  lesion-mask effect were too narrow. The bootstrap functions now take `clusters` (the image of
  each row) and draw whole images; the probe suites, the mask audit and `compare_arms` use it.
  (3) **Memory:** the bootstrap built all resamples in one array (10 000 x number of probes);
  for a full validation split that is gigabytes. Resamples are now drawn one at a time, with
  the same random numbers as before (tested).
- Verified: ruff check, ruff format, pytest (646 passed, 13 skipped: this session cannot install
  torch, because the PyTorch download host is blocked by the network policy and the PyPI wheel
  is the 2.5 GB GPU build; the torch tests run on Kaggle, see RC-M1).
- Commit: see `git log` on `research-loop`.
- Next: continue the bug hunt (data, training, pruning, budgets, recovery, efficiency).
- Needs the team: nothing new.

## Iteration 36: 2026-10-12 (interactive)
- Stage / item: bug hunt, part 2: training data and the teacher cache.
- Did: **The teacher cache covered all 143,594 training rows** while every student run and
  recovery trains on `training.data_subset` rows; generating that cache with the 7B teacher is
  the most expensive job of the project. And **E1 and E2 drew different examples** whenever the
  cache did not cover the whole split (E2 drew only from cached rows, E1 from all rows), and
  every seed drew a different subset. New: `offline_kd.training_pool` draws one pool from the
  whole training split with `seeds.data_split`; E1, E2 (`run_student_training`), the recovery
  (`run_prune_and_recover`, its first 25 %, so inside the E2 pool) and the teacher cache
  (`teacher_cache.pool_size`, new in `configs/experiments/E0.yaml`) all use it, and training
  stops with a clear error if a pool example has no cached teacher answer. `seeds.data_split`
  set to 20261012, the seed RC-D1 already uses. The cache metadata now records the image size,
  so a resumed cache cannot mix shards made at two sizes. Tests: pool nesting and seed
  independence, the cached pool, the image-size check, and a config test that
  `teacher_cache.pool_size` equals `training.data_subset`. RC-E0b names the new setting; RC-M1
  now runs the whole test suite on Kaggle (the torch tests cannot run in this session).
- Verified: ruff check, ruff format, pytest (651 passed, 13 skipped without torch).
- Commit: see `git log` on `research-loop`.
- Next: bug hunt part 3 (pruning, budgets, efficiency), then quantization (S08).
- Needs the team: confirm the fixed training pool (open-decisions table; Soheil).

## Iteration 37: 2026-10-12 (interactive)
- Stage / item: S08, D08 memo (quantization tools and settings) and the answer.
- Did: wrote `docs/decisions/D08_quantization.md` from primary sources read 2026-10-12
  (`transformers` quantization overview and compressed-tensors docs, GPTQModel README 7.5.0,
  bitsandbytes README 0.50.0, the AutoAWQ deprecation notice, the llm-compressor README, the
  LLM.int8 paper, GRACE's paper record, README and `grace_modules.py`). Key facts: AutoAWQ is
  archived; `transformers` runs int8 W8A8 checkpoints decompressed (no int8 kernel) and fp8 only
  on SM89+; GPTQModel lists Qwen2.5-VL and Turing kernels. Soheil answered: GPTQ 4/8 bit
  (GPTQModel, group 128) and LLM.int8 for `w8a8`; E4 option B (4-bit learned-step-size
  quantization trained with LoRA and GRACE's confidence-gated decoupled distillation on the
  cached top-20); 128 calibration images shared with pruning; `w8a8` kept. Applied:
  `configs/quantization.yaml` (shared recipes), E3/E8/E9 inherit it, E4 carries the option-B
  settings, E9 names the teacher config; decisions log, D08 status, memo index, inbox.
- Verified: ruff check, ruff format, pytest (all passed without torch).
- Commit: see `git log` on `research-loop`.
- Next: `compression/quantization/ptq.py`, the kernel check, the E3/E8/E9 stage and model
  loading, run cards RC-Q0, RC-E3, RC-E9; then E4 (`qakd.py`, RC-E4).
- Needs the team: nothing new (RC-Q0 will be ready after the next iteration).

## Iteration 38: 2026-10-12 (interactive)
- Stage / item: S08, post-training quantization (E3, E8, E9) and the kernel check.
- Did: GPTQModel quantizes models loaded from disk, but E8 starts from pruned E7 models whose
  layers have different widths and cannot be reloaded that way. So GPTQ runs on the model in
  memory: `grid.py` (symmetric group-wise grid, packing in the GPTQ word layout), `gptq.py`
  (the GPTQ algorithm of Frantar et al., a float64 NumPy reference and the same steps in torch),
  `ptq.py` (recipes from `configs/quantization.yaml`, calibration on the same 128 images as the
  pruning criteria, sequential layer-by-layer GPTQ with the inputs of each layer coming from the
  already rounded layers, our own checkpoint format of codes and scales plus a manifest, loading
  that rebuilds the parent: E2, pruned E7 or the teacher), `kernels.py` (GPTQModel kernel
  modules packed by GPTQModel itself from our codes and checked against our dequantized weights
  on random inputs, LLM.int8 layers, a reference module that never counts as a kernel, and the
  kernel report), `smoke.py` plus `scripts/smoke_quantization.py`. `check_low_precision_kernels`
  is implemented and the benchmark writes `low_precision_kernels_ok` for E3, E4, E8, E9; the
  runner loads E3/E8/E9. Run cards RC-Q0 (ready), RC-E3 and RC-E9 (blocked).
- Verified: ruff check, ruff format, pytest (687 passed, 14 skipped without torch). The GPTQ
  reference is tested here (equals plain rounding for uncorrelated inputs, beats it on correlated
  ones, packing round trips); the torch tests (`tests/test_ptq_torch.py`: torch GPTQ against the
  reference, the tiny model quantized, saved and reloaded, the stage files, and on a GPU the
  GPTQModel and LLM.int8 modules) run on Kaggle in RC-M1 / RC-Q0.
- Commit: see `git log` on `research-loop`.
- Next: E4 (`qakd.py`: 4-bit learned-step-size quantization trained with LoRA and the
  confidence-gated decoupled distillation), RC-E4.
- Needs the team: run RC-Q0 (Soheil, one T4, about an hour as an estimate).

## Iteration 39: 2026-10-12 (interactive)
- Stage / item: S08, E4 (quantization-aware distillation, D08 option B) and RC-E4.
- Did: `compression/quantization/qakd.py`: 4-bit symmetric group-wise quantization with a
  learned step size per group (LSQ gradient, start at the plain-rounding scales); LoRA trained
  *through* the rounding (`QATLinear` uses `quantize(W + B A)`), so the exported codes are
  exactly the trained model; GRACE's confidence-gated decoupled distillation computed on the
  cached top-20 (formula from GRACE's `grace_modules.py`: alpha 1, beta 4, temperature 2, gate
  `exp(-H / log V)` with the mass outside the top 20 as one outcome); a NumPy reference for the
  gate, the loss and the quantizer. The shared trainer gained `kd_loss` (`topk_kl` default,
  `gated_dkd` for E4) and `attach_adapter`; `training.mode: qakd` runs the E4 stage on the E2
  training pool; the export uses the E3 `w4` checkpoint format, and the runner loads E4 on the
  pretrained student. E4 config inherits `configs/quantization.yaml` and sets gradient
  checkpointing (memory only). Run card RC-E4 (blocked).
- Verified: ruff check, ruff format, pytest (691 passed, 15 skipped without torch). Here: the
  decoupled terms add up to the KL divergence (TCKD + (1 - p_t) NCKD), the gate, masking and
  the LSQ gradient values. On Kaggle (`tests/test_qakd_torch.py`): the torch loss and quantizer
  against the references, the exact export, and the E4 stage on the tiny model reloaded with the
  same answers.
- Commit: see `git log` on `research-loop`.
- Next: pre-registration draft (S07).
- Needs the team: RC-Q0 (Soheil).

## Iteration 40: 2026-10-12 (interactive)
- Stage / item: S07, pre-registration draft, freeze guard, headline metric.
- Did: rewrote `docs/preregistration.md` as a complete draft: decided items with their sources
  (models and revisions, data and split seed, deduplication, budgets, training, recovery,
  pruning, quantization), data-dependent items as rules filled from RC-D1 / RC-S0 / RC-B0, and
  the team's questions as marked proposals (finding inclusion thresholds, prevalence cut points,
  cap and tiers, the "best of E5/E6" comparator, the headline accuracy of H1/H4, the training
  pool). The analysis plan now says the bootstrap resamples images (iteration 35). The weight
  table carries the rules and proposals. **Freeze guard:** `cli.run_stage` refuses every stage
  of E3-E9 and A1-A6 while `preregistration.frozen_on` is open (exit 4, "configuration
  incomplete"); RC-G2 now requires the freeze (otherwise the weights could be adjusted after the
  pilot). **Headline metric:** the overall probe accuracy mostly measures specificity (most
  images lack most findings), so a model drifting to "no" keeps it while losing recall;
  `macro_balanced_accuracy` (per finding mean of sensitivity and specificity, image-level CI)
  is now computed by the clinical suite and proposed as the headline for H1 and H4.
- Verified: ruff check, ruff format, pytest (698 passed, 15 skipped without torch), including a
  test that answering "no" everywhere keeps 90 % accuracy but 50 % balanced accuracy, and the
  guard on every compression script.
- Commit: see `git log` on `research-loop`.
- Next: pruning grid run cards RC-E5 to RC-E8 (S09), ablation code and cards (S10).
- Needs the team: the draft's [team] items (open-decisions table).

## Iteration 41: 2026-10-12 (interactive)
- Stage / item: S09, run cards for the full pruning grid.
- Did: wrote RC-E5 (magnitude, activation, Taylor x B1-B3 x 3 seeds, 27 runs), RC-E6 (9 runs),
  RC-E7 (9 runs, keeps the pruned models) and RC-E8 (the E7 models + the `w4` GPTQ recipe,
  9 runs). Each run is evaluated on validation (stage 06 inside `run_experiment.py`) and then
  on test (`06_evaluate.py -o evaluation.split=test`, written to `metrics_test.csv`). Pass
  criteria fixed in advance: footprint inside the 3 % band (a miss is reported and marked, never
  re-tuned), parameters really removed, the same recovery fingerprint in every run, protected
  layers kept; for E8 also the kernel check, 128 calibration images and the number of quantized
  matrices. RC-E3, RC-E4 and RC-E9 got the same test-split evaluation line. All four cards are
  blocked until the freeze, RC-E2, RC-B0 (B1-B3) and D07 section 1; the runtime estimate is
  filled in from the RC-M1 and RC-E2 speeds when a card is set to `ready`.
- Verified: ruff check, ruff format, pytest; the commands in the cards use only existing
  scripts and flags; `outcomes*.npz` and `outputs/` are git-ignored.
- Commit: see `git log` on `research-loop`.
- Next: ablations A1-A6 (S10): check the variant wiring and write RC-A1 to RC-A6.
- Needs the team: nothing new.

## Iteration 42: 2026-10-12 (interactive)
- Stage / item: S10, ablation wiring and run cards RC-A1 to RC-A6; two pipeline flaws.
- Did: checked that every ablation setting reaches the code (weighting, criterion, calibration
  size, effect definition, unit types). **Flaw 1 (A3):** every arm ranks units by score per
  parameter (D07); for random scores this sends whole layers first (a layer is about 100 times
  a channel group), so A3 tested random *layer* removal (estimate on the student's unit sizes:
  about 98 % of the removed parameters at a 30 % cut). A3 now ranks without the division
  (`score_normalisation: none`); proposal for the team. **Flaw 2 (score reuse):** stage 04
  reused saved scores when only the unit set, calibration size and seed matched, so a changed
  `pruning.clinical` setting (for example the scoring method of D07 section 1, decided after
  the RC-G2 pilot) or a retrained E2 would have silently reused old scores. The fingerprint now
  holds the criterion's own settings (clinical: also the domain's findings, the probe and the
  weight table) and a hash of the E2 adapter. **E7 reuse:** `A4:n128` and `A5:logprob_drop` have
  exactly E7's settings (test); proposal: report E7's B2 runs for them
  (`registry.SAME_AS_E7`, the ablation table falls back to E7 only when the arm has no runs).
  Wrote RC-A1 to RC-A6 (27 runs, 33 without the reuse), all blocked like the pruning grid; RC-A5
  states that the KL effect needs exact scoring, so the unit set of A5 follows D07 section 1. The
  pruning cards now also commit the scoring settings file, so a later session can reuse scores.
- Verified: ruff check, ruff format, pytest (new light tests: A3 order, fingerprint, identity
  of the reused arms, table fallback); paper tables regenerated.
- Commit: see `git log` on `research-loop`.
- Next: S11 aggregation and figures (the A4 curve, the comparisons step from `outcomes*.npz`),
  RC-X1 and RC-T1.
- Needs the team: A3 ranking and the E7 reuse (pre-registration section 7).

## Iteration 43: 2026-10-12 (interactive)
- Stage / item: S11, the comparison step and the figure inputs.
- Did: **comparison step** `scripts/09_compare_arms.py` (`evaluation/compare_stage.py`): reads
  every run's `outcomes_test.npz`, checks that all runs asked the same probes, averages each
  probe over the arm's seeds, draws one sequence of image-level resamples (seed 0) and computes
  per arm and resample the headline accuracy, small-finding recall, rare-group recall and ECE.
  From that one table: H1 drop gaps against E2 for every arm of E3-E8, H3 (E7 against the
  comparator chosen on validation; lesion-mask effect bootstrapped over the audited probes;
  Holm over the two endpoints), H2 (matched budget rule, proposal), H4 (Kendall's tau of the
  headline order against three clinical orders), and McNemar per finding on the majority answer
  with Holm across findings. An arm with a missing seed is left out and listed in
  `results/comparisons/choices.json`. The metrics equal those of the evaluation stage and the
  intervals equal `paired_bootstrap_test` on the same seed (tests). Speed: about 2 minutes for
  a synthetic 750-image, 15-finding, 42-arm stand-in at 10,000 resamples on this session's CPU
  (estimate for the real split). **Flaws fixed:** (1) F5 and the rare row of F2 read metric
  names no stage writes (`flip_rate_lesion_masked`, `rare_finding_recall`), so they would have
  stayed empty with real results; their test fixture used the same wrong names. A new test
  checks every metric a table or figure reads against the names the stages write. (2) No card
  evaluated E0, E1 and E2 on the test split (they run before the freeze), yet E2 is the
  reference of H1 and of every table: new card RC-R1. (3) The results loader rejected
  comparison names with a variant (`E5:taylor_vs_E2`). (4) The image-reliance probe subset
  depended on the run seed when capped; now fixed like the mask audit. Outcome files now also
  store `probe_has_mask` and `audit_findings`. Also: `evaluation.headline_accuracy`
  (proposal: macro balanced accuracy) drives F1 and F4; T2 shows both accuracies; T5 shows
  throughput. Card RC-C1 (CPU) runs steps 09 and 08; the quantization cards now keep their
  outcome files for it.
- Verified: ruff check, ruff format, pytest; paper tables regenerated.
- Commit: see `git log` on `research-loop`.
- Next: RC-T1 (final timing on the rented GPU, kept apart from the development numbers),
  RC-X1 (external test), the A4 curve and the appendix tables.
- Needs the team: H2 matching rule and McNemar on the majority answer (pre-registration).

## Iteration 44: 2026-10-12 (interactive)
- Stage / item: S11, final timing, external test (part A), A4 curve.
- Did: **flaw fixed:** the final timing on the rented GPU would have rerun stage 07 into the
  same `efficiency.csv` as the Kaggle T4 development numbers, overwriting them run by run and
  mixing two GPUs in T5. With `hardware.timing_role: final` stage 07 now writes
  `efficiency_final.csv` (metrics `final:<name>`, the rented GPU from `hardware.final_timing`)
  and T5 reads only those rows. Run card **RC-T1** (14 runs at seed 0, seeds 1-2 if the credits
  allow; runtime estimate from RC-B0 when it is set to ready). **RC-X1 part A** (Farzan, no GPU):
  verify EndoBench's terms (stop if unclear), record its format, and count with the new
  `scripts/prepare_data.py overlap` how many of its images are near-copies of our train,
  validation and test images (counts only). The loader and part B come after part A, because
  the format and licence are not verified (nothing invented). Data card
  `docs/data_cards/endobench.md` with the D02 facts and the open items. Appendix figure for A4
  (both primary endpoints against 32 / 64 / 128 / 256 calibration images; 128 falls back to
  E7's B2 runs, as in T4).
- Verified: ruff check, ruff format, pytest; figures regenerated.
- Commit: see `git log` on `research-loop`.
- Next: the remaining appendix outputs (per-finding table, reliability and risk-coverage, E9,
  free-text rates, hyper-parameters and compute, student selection), then S12.
- Needs the team: the timing GPU and precision; RC-X1 part A.

## Iteration 45: 2026-10-12 (interactive)
- Stage / item: S11, appendix outputs.
- Did: `evaluation/appendix.py`, called by step 08, writes `appendix_sensitivity`,
  `appendix_specificity`, `appendix_calibration`, `appendix_free_text`, `appendix_e9`,
  `appendix_compute`, `appendix_student_selection` and `appendix_hyperparameters` (read from the
  experiment configs, open values `--`) and the reliability and risk-coverage plots. The
  calibration suite now also writes the reliability-diagram points and the risk at 10 % ... 100 %
  coverage. **Gap fixed:** the compute-used table had nothing to read for the teacher cache,
  the evaluations and the benchmarks; those stages now record `teacher_cache_seconds` (summed
  over the resumed sessions), `evaluation_seconds` and `benchmark_seconds`. The compute and
  selection tables read every committed row (bookkeeping tied to no split); all result tables
  read the test split only. Step 08 takes the headline accuracy from `configs/base.yaml` by
  default, so the test and the script draw the same figures. The paper appendix inputs every
  generated table and figure; its student-selection paragraph still described the dropped
  10-5-3-1 rounds and now describes the one-student checks (D05 amendment). Shared report and
  figure helpers are public now (no private imports across modules).
- Verified: ruff check, ruff format, pytest; tables and figures regenerated. LaTeX is not
  installed in this session, so the paper was not compiled; `tests/test_paper.py` checks that
  every input and figure exists.
- Commit: see `git log` on `research-loop`.
- Next: S12 (paper text: method, setup and related work from verified sources; results only
  through generated macros), while the run cards wait for the team.
- Needs the team: nothing new.

## Iteration 46: 2026-10-15 (interactive)
- Stage / item: S04, S05b, S08: reading the Kaggle runs RC-M1 and RC-Q0 (both passed).
- Did: `quantization.kernel_class` = TorchLinear and `quantization.library_versions` (a package ->
  version mapping, read by `ptq.library_versions_from_config`; the quantization stage records
  the pinned and the installed versions in each checkpoint's manifest). Pinned gptqmodel 7.6.0
  and bitsandbytes 0.50.2 in `requirements/train.txt`, added `torchao>=0.16.0` (Kaggle's 0.10.0
  breaks peft 0.21.2); a test keeps the pins and the config in step. The RC-Q0 kernel choice now
  takes the fastest w4 class among those passing both w4 and w8 (RC-Q0's result unchanged).
  GPU-session tests: the ones that assumed no CUDA now check `torch.cuda.is_available()` either
  way. **Root cause of the reload failures:** not the GPU (the tiny test models run on the CPU
  even in a GPU session) but the save format: scales were stored in 16 bit while the 32-bit
  test models installed them in 32 bit, so a reload moved log-probabilities by up to 4e-4 on
  Kaggle's CPU. Scales are now stored in 32 bit; the 1e-4 tolerances stay as they were. Real
  models are 16 bit, so no result changes. **Also fixed:** the committed `RC-Q0.csv` started
  with a pasted `==== RC-Q0.csv` line (the results check rejected it; the line was removed,
  no number changed), and `results/summary/all_rows.csv` stored absolute source paths, so the
  committed summary depended on the machine (now relative to `results/`). RC-S0 set to
  `ready` with the two models named; the RC-M1 / RC-Q0 requirements of the other cards marked
  met; D07's cost table recomputed with the measured 0.199 s per probe (proposed scoring mix:
  about 3.8 h per seed instead of 2.3 h, an estimate); D08 and the decisions log record the
  RC-Q0 outcome.
- Verified: ruff check, ruff format, pytest on CPU (the torch tests are skipped here: the two
  reload tests and the CUDA-aware tests run next on Kaggle).
- Commit: see `git log` on `research-loop`.
- Next: S12 paper text while RC-S0 runs; after RC-S0, the image side, G2 threshold and
  training length proposals.
- Needs the team: run RC-S0.

## Iteration 47: 2026-10-16 (interactive)
- Stage / item: S05b, reading RC-S0 (both models pass gate G1).
- Did: the two R0 metrics files first reached `main` only; the copies uploaded to
  `research-loop` (identical content) are the ones used. Added `optimum>=1.24.0` to
  `requirements/train.txt` (peft 0.21.2 fails on every LoRA layer next to gptqmodel without it,
  33 test failures on Kaggle); a test checks the line. **Ranking fix:** the selection code
  ranked `student_selection.candidates`, which still listed the ten models, so `--rank R0`
  stopped on a model that was never run; `candidates` is now the student and its fallback, the
  ten are kept as `candidates_full_protocol` (not read by the code, model configs kept); tests
  check the pool and rank the committed CSVs without torch. Ran `select_student.py --rank R0`
  here: both pass, `results/selection/R0/ranking.csv` committed. **Proposals** (D05 "Round 0
  numbers and proposals", pointer in the inbox): image side 448, G2 threshold 0.10 (the teacher's
  Gate 1 drop), data_subset 10,000 provisional with a cost table (estimates); Round 1 settings
  not needed. D07: the 2B column now uses the measured 0.074 s (proposed scoring mix about 3.3 h
  per seed). **Flag:** the D06 micro-batch of 4 may not fit one T4 for the 3B (estimate 14.0 of
  15.6 GB from the one-example LoRA step); RC-E1 now measures it on seed 0 and stops on an
  out-of-memory error. D06 unchanged.
- Verified: ruff check, ruff format, pytest on CPU; summary and appendix tables regenerated.
- Commit: see `git log` on `research-loop`.
- Next: pin the student revision after the team confirms; RC-D1 (Farzan) is the next card.
- Needs the team: answers to the RC-S0 proposals (inbox).

## Iteration 48: 2026-10-16 (interactive)
- Stage / item: S05b, Soheil's answers to the RC-S0 proposals.
- Did: recorded the four decisions (decisions log, D05, D06, inbox): `training.data_subset` =
  10,000 and `steps` = 625, `teacher_cache.pool_size` = 10,000; the image side stays TODO (448
  provisional) because a polyp of 5 % of the width is about 22 px at 448, under one 28 x 28
  patch; G2 unchanged. **Task A:** run card RC-S0b and `scripts/measure_image_sides.py`
  (`models/image_sides.py`): student on one T4 and teacher on two, at 448, 560 and 672, on the
  synthetic images drawn at 1344 x 1008 (the loader only shrinks, so the 448 x 336 RC-S0 images
  would look the same at every side); one LoRA step at micro-batch 1, 2 and 4, an
  out-of-memory error written as a row; a print-only step for the adapter and processor image
  settings ("not stated" when absent). Decision rule in D05 (largest side whose projected GPU
  hours fit `TODO: team GPU hours available`); D06 micro-batch amendment written as a proposal
  only. RC-E0a, RC-E0b and RC-E1 wait on RC-S0b. **Task B:** pre-registration section 6 adds the
  training-length check (E2 and E7 at B2, seed 0, 30,000 examples, secondary); a test shows the
  30,000 pool begins with the 10,000; E7@30k starts from E2@30k with 25 % recovery; run card
  RC-L1 written blocked, with the code it needs listed (run identities, the pruning parent read
  from config in four places, a teacher cache extension, the comparison rows).
- Verified: ruff check, ruff format, pytest on CPU; summary and appendix tables regenerated.
- Commit: see `git log` on `research-loop`.
- Next: read RC-S0b and propose the side; then the RC-L1 code.
- Needs the team: run RC-S0b; the GPU hours available; G2 threshold; recovery rounding.

## Iteration 49: 2026-10-16 (interactive)
- Stage / item: S05b, RC-S0b run 1 (Soheil, Kaggle, commit 5613b7f): stopped by a script bug.
- Did: **Diagnosis checked in the code:** the script deleted its model reference and called
  `gc.collect()` and `torch.cuda.empty_cache()` after every step, after a success and after a
  failure, so no variable of the script held the second copy; something below it kept a
  reference, also after a successful step (micro-batch 1 passed at 9.38 GB, micro-batch 2
  failed at 15.4 GB). Which object it was cannot be found without a GPU. **Fix:** every
  (side, step) runs in its own child process (`measure_image_sides.py child`); the parent
  writes each child's rows as it ends and replaces that step's earlier rows for the side; a
  failure (out of memory, a crash, a timeout, no rows) is `..._ok` = 0 with the peak when known,
  and the run goes on. LoRA steps: a warm-up step, then a timed step measured like RC-S0's
  `r0_lora_step_seconds` (run 1's 6.68 s included the adapter attach). Added steps with gradient
  checkpointing (`lora_gc_mb<b>`, measurement only; D06 proposal lists it as an alternative,
  defaults unchanged). Pinned the student revision `66285546...` (the 2B fallback stays TODO;
  the settings step prints the config and hub revisions of all three models and says "revision
  not pinned" instead of crashing). Fixed the out-of-memory test for CUDA. RC-S0b card: run 1
  recorded, commands, reading rule and runtime estimate updated; RC-E1 and D06 memory flags.
- Verified: ruff check, ruff format, pytest on CPU, including the real child processes on the
  CPU (a model that cannot load: every step recorded as failed, the run goes on).
- Commit: see `git log` on `research-loop`.
- Next: RC-S0b run 2; then the GPU-hour projection per side.
- Needs the team: run RC-S0b run 2; the GPU hours available.

## Iteration 50: 2026-10-17 (interactive)
- Stage / item: S05b closed, S03 next. Soheil's decisions of 2026-10-17 and Tasks 1-5.
- Did:
  - **Decisions:** image side 672, G2 0.10, micro-batch 1 x 16 without gradient
    checkpointing for every training run (E4 too; its memory at 1 x 16 is unmeasured), 90 GPU h
    per week (30 per person), RC-D1 by Soheil. Recorded in the configs, the decisions log, D05,
    D06, D07 (scoring cost at 672) and the pre-registration.
  - **Task 1:** RC-D1 writes ONE shared-data folder (`data/` + `private/` +
    `bundle_manifest.json` with the SHA-256 of every file, the commit, the licences, the
    split hash; `prepare_data.py bundle` and `verify`). Every stage takes `--data-root` and stops
    (exit 5) if a hash differs. A second CPU pass (`counts`) recounts once the label values are
    filled: the first pass writes no positives, because `values: {}`.
  - **Task 2:** hand-offs (`utils/bundles.py`, `handoffs.py`, `scripts/handoff.py`) for the
    teacher cache, adapters, pruned and quantized models, outcomes and resume states, with a
    manifest (SHA-256, commit, config hash, experiment, seed, budget, the settings that must
    match). `--from` verifies them and links them in place. CPU tests.
  - **Task 3:** `scripts/run_card.py` + `src/medcompress/cards.py` (one plan per card) +
    `notebooks/run_card.ipynb` for Save & Run All. The runner checks the environment, verifies
    the inputs, runs the steps, writes the hand-offs and the results to commit, and prints
    section 6. Training had no resume: `train_lora` now saves its state every 50 updates and
    continues from it (CPU test here, tiny-model test on Kaggle); recovery and QAKD too. The
    teacher cache times its first 100 answers and writes them at once.
  - **Task 4:** owners re-assigned. E1 and E2 seeds are split Soheil 0, Farzan 1, Amir 2; the
    grid seeds Amir 0 and 2, Farzan 1; the ablation seeds (proposal, for time) Soheil 0,
    Farzan 1, Amir 2. Section 2b of each card was generated from the plans. `docs/schedule.md`
    and `docs/team_setup.md` written; run reports go to `docs/runs/reports/`, so commits do not
    clash.
  - **Task 5:** the freeze list in the inbox.
  - **Found and fixed:** the compression arms had no `model.config`, so they would have
    stopped before loading E2; they now use `components.student`. Loading E2 now checks the
    adapter before the model, so nothing is downloaded for nothing.
  - **Found, for the team:** A1/A2 score again what D07 says they reuse (about 48 h; freeze
    list item 15). The benchmark step of E1/E2 waits on `budgets.measurement.hardware`; the
    runner skips it.
- Verified: ruff check, ruff format, pytest on CPU; summary and appendix tables regenerated.
- Commit: see `git log` on `research-loop`.
- Next: RC-D1 pass 1, then the label values (agent) and pass 2.
- Needs the team: run RC-D1; approve the freeze list; check the T4 x2 quota rule and the
  session limit; collaborator access.

## Iteration 51: 2026-10-18 (interactive)
- Stage / item: S03 and S05, from RC-D1 run 1 (the official split is by question, not by image).
- Did:
  - **Task A:** `prepare` re-splits all 6,449 images. Near-duplicates (dHash <= 4,
    transitive, union-find) are grouped; whole groups are assigned 70 / 15 / 15 %, stratified by
    finding answer value and Kvasir-SEG mask (a group version of iterative stratification).
    It checks that no held-out image is within 4 bits of train, and counts the 5-17 bit tail,
    the groups, the per-split answer values and the official split's overlap. Kvasir-SEG is
    found under /kaggle/input with `find`. RC-D1 is ready for run 2.
  - **Task B:** RC-TT0 and `scripts/teacher_feasibility.py`:
    - one LoRA step of the 7B base in fp16 over two T4s and in QLoRA (NF4) on one T4, each with
      and without gradient checkpointing, one process per setup;
    - the published `adapter_config.json` read and printed;
    - rule 3 applied: setup, N and the projected hours (estimates).
  - **Task C:** RC-TT1 and `scripts/train_teacher.py`:
    - the plan comes from RC-TT0's result file;
    - the examples follow one seeded order stratified by question type;
    - saves about every 30 minutes, and resumes from the furthest state, including one in an
      attached previous output;
    - writes the hand-off with N, steps and setup in its manifest, then runs validation and
      Gate 1 when they can run;
    - `--extend` is the quality rule's one extension.

    Also: a cosine schedule, losses on a model split over two GPUs, the `teacher_adapter`
    hand-off kind, and an NF4 record of the teacher's evaluation.
  - **Task D:** the teacher config now points at our adapter (it stops before any download if
    the adapter is not attached). The SimulaMet adapter is kept in its own config for the
    appendix item. RC-E0a, RC-E0b, RC-E9 and RC-R1 wait for RC-TT1. The decisions are recorded
    in the log and in D01, D02, D04 and D06.
- Verified: ruff check, ruff format, pytest on CPU.
- Commit: see `git log` on `research-loop`.
- Next: Task E (pre-registration wording, data card), then RC-D1 run 2's counts.
- Needs the team: RC-D1 run 2, RC-TT0, RC-TT1 (Soheil, tonight); the T4 x2 quota rule.

## Iteration 52: 2026-10-18 (interactive)
- Stage / item: S03, D02 amendment 2 (from RC-D1 run 2: the 4-bit dHash groups missed adjacent
  frames; a larger dHash threshold alone would chain unrelated images).
- Did:
  - **Two stages** in `data/dedup.py`: candidates within 12 bits; a crop signature (the central
    60 %, grey, 32 x 32 by area average, a 4 px Gaussian blur subtracted); the measure is the
    highest Pearson correlation over shifts of up to 3 px, both ways round; union-find over the
    confirmed pairs and the pairs within 4 bits; the chaining guard (STOP above 5 % of the
    images, groups of three or more). A matrix version scores every cross-split pair.
  - **`prepare`** uses them; new rows: group sizes, the settings, the pairs of each stage, the
    confirmed duplicates across splits (must be 0), the crop-correlation tail, the held-out
    images that match a training image beyond 12 bits, the 24 closest cross-split pairs. The
    threshold is read from `near_duplicates.min_correlation` (open: exit code 4) or
    `--confirm-threshold`; the guard exits with code 7.
  - **`prepare_data.py calibrate`**: the distribution over all candidate pairs by dHash band,
    2,000 random controls beyond 12 bits, a threshold table (0.30 to 0.95) with the guard, a
    provisional proposal, a contact sheet (private PNG) and aggregate rows. Runner card
    `RC-D1-calibrate` (with run 2's shared data, or after an export).
  - RC-D1 card: the calibration step, run 3, what to paste back, run 2 recorded. RC-TT0: does
    not wait for RC-D1. RC-TT1, RC-E0a, RC-E0b: RC-D1 run 3. Data card: the method and the
    no-patient-ID limitation. D02, decisions log, pre-registration, schedule, queue, inbox.
  - CPU tests on synthetic images: candidates; identical, re-encoded, brighter and shifted
    copies joined; different images not; overlays ignored; the guard; determinism and
    symmetry; the calibration and the final sheet; the runner plans.
- Verified: ruff check, ruff format, pytest on CPU.
- Commit: see `git log` on `research-loop`.
- Next: choose `min_correlation` from the calibration printout and sheet; then RC-D1 run 3.
- Needs the team: the calibration step and run 3 (Soheil); RC-TT0 can run now.

## Iteration 53: 2026-10-19 (interactive)
- Stage / item: S03 and S05, from the calibration step (commit b4cf740) and RC-TT0 (commit
  3afb035), checked against the committed files.
- Did:
  - **D02 amendment 2, final values:** `min_correlation` 0.65; no pair joined on the dHash
    alone (the 0-4 bit pairs left apart are counted, in all and across splits, and shown);
    the chaining guard at 10 %. `--close-bits` names the reported 0-4 bit band
    (`--dedup-threshold` still works). The final contact sheet has three bands: the 24 most
    similar cross-split pairs by the crop, the 24 closest by the dHash, and the 0-4 bit pairs
    left apart. The calibration command follows the final rule.
  - **RC-TT1:** a T4 x2 hour counts once (config), so N = 38,000 from the committed RC-TT0 file
    (2,375 updates; about 14.7 h, an estimate). The LoRA uses the published adapter's target
    modules inside the decoder layers (`layer_modules`), read at the start and printed; the run
    stops before training if a name matches no layer there, or if the file's rank, alpha or
    dropout differ from RC-TT0's. The published module list could not be read here (the hub is
    not reachable from the agent's session); the RC-TT0 printout was not committed.
  - Regenerated the summary tables from the newly committed result files (the paper test
    failed on the base commit).
  - Docs: RC-D1 (run 3, the calibration record), RC-TT0 (done), RC-TT1, D01 amendment 2, D02
    final values, the decisions log (with the embedding fallback), STATUS, the schedule, the
    data card, the pre-registration, the session-limit line of every card.
- Verified: ruff check, ruff format, pytest on CPU.
- Commit: see `git log` on `research-loop`.
- Next: RC-D1 run 3's final contact sheet and counts; RC-TT1's target printout.
- Needs the team: RC-D1 run 3, then RC-TT1 (Soheil); the Kaggle session time limit.

## Iteration 54: 2026-10-19 (interactive)
- Stage / item: S03, D02 amendment 3 (RC-D1 run 3 not accepted: same-scene pairs across splits
  that both the dHash and the crop correlation missed).
- Did:
  - `data/embeddings.py`: two views (whole image, central 60 %), 224 x 224, the model's own
    normalisation, pooled output, L2, cosine; the hub model loaded at a resolved revision with
    its licence recorded; a numpy stand-in for CPU tests; a self-check on synthetic shifted,
    blurred, rescaled and brightened copies; exact all-pairs search above a threshold.
  - `data/candidates.py`: candidates from cosine k-NN (k = 20, both views), dHash within 12
    bits, the 5 highest crop correlations per image (one all-pairs pass) and run 3's sheet
    pairs; the 450 rules; a rule applied to all pairs; connected-component groups.
  - `data/labelling.py`: the stratified sample (about 300 pairs, seed 20261012, weights),
    numbered sheets without scores, the template, reading the labels, Cohen's kappa, Wilson
    intervals, weighted estimates with a stratified bootstrap, the rule choice with the guard.
  - `data/embed_step.py`, `prepare_data.py embed` and `score-labels`; `prepare` runs run 4 with
    the chosen rule (read from the committed labels file), the bands by cosine, crop and dHash,
    and the strict test subset (margin 0.05); `09_compare_arms.py --strict` reports the
    comparisons on it (`results/comparisons_strict/`).
  - Run cards RC-D1-embed and RC-D1-label (rater instructions); RC-D1 run 4; RC-TT1 waits for
    it. D02, the decisions log, the pre-registration, the data card, the schedule and STATUS.
  - The paper's data table reads `data/summary.csv` only, as its docstring said.
- Verified: ruff check, ruff format, pytest on CPU; the candidate step timed here at full scale
  (199 s for 6,449 synthetic signatures, 4 cores).
- Commit: see `git log` on `research-loop`.
- Next: pin the embedding model's revision and licence from RC-D1-embed's printout; the labels'
  scores; run 4.
- Needs the team: RC-D1-embed (Soheil), a second rater, RC-D1-label, run 4.

## Iteration 65: 2026-11-07 (interactive)
- Stage / item: S06, RC-E2.
- 2026-11-07 E2 seed 0 OOM on one T4 (torch.OutOfMemoryError, 14.56 GiB, in `_step_loss`: when the teacher's cached answer differs from the ground truth, two forward passes kept both autograd graphs alive until one backward). Fix: the CE term is backpropagated first and its graph freed, then the teacher batch is forwarded and the KL term backpropagated (`offline_kd._step_backward`); no change to loss or settings; E2 seeds 0, 1, 2 all run on the fix commit.
- Verified: the gradients of the split backward equal those of one combined backward on the tiny
  model, for a teacher-differs and a teacher-same example (`tests/test_training.py`); run here
  with torch 2.11.0 on CPU, with the other torch tests (training, recovery, QAKD, selection).
- Recovery (`compression/recovery.py` -> `train_offline_kd` -> `train_lora`) and QAKD (`train_lora`)
  go through the same step and need no further change.

## Iteration 66: 2026-11-08 (interactive)
- Stage / item: S06, RC-E2 seed 0's results.
- Committed unchanged: `results/E2/nobudget/seed0/metrics.csv` and `environment.json` (the
  upload `environment.txt` renamed, content the same).
- RC-E2 section 6 filled (the commit hash stays TODO: it is read from the `e2-seed0-adapter`
  manifest); section 6b: the skipped steps, with `scripts/skipped_steps.py` (CPU, writes
  nothing; not run yet) and the loss scale derived from the GradScaler defaults (65,536 x
  0.5^16 = 1.0, not measured).
- `docs/results/E2.md`: E2 seed 0 against the E1 seeds, validation only; no E2-minus-E1 claim at
  the operating point until E1's `op_*` rows exist.
- Hours recomputed with E2's 27.2 s per update (schedule sections 1, 2, 4 and 7; RC-E1 note,
  RC-E2, RC-E4, RC-L1, the card index). The design is unchanged.

## Iteration 67: 2026-11-08 (interactive)
- Stage / item: S06 (RC-E1 section 3c) and S07 (the seed plan, a pre-freeze amendment).
- Job A: `results/E1/nobudget/seed0/metrics.csv` committed as uploaded (31 rows written by the
  rescoring: 12 already committed and unchanged, 19 new `op_*`); RC-E1 section 6 for 3c (torch
  2.11.0+cpu, transformers 5.20.2, commit b5f6197); `docs/results/E2.md`: E2 seed 0 minus E1
  seed 0 at the operating point (validation, in-sample).
- Job B: the seed plan of Soheil and Amir (pre-registration section 11 item 12) in the
  pre-registration (sections 5, 6, the ablation row, item 12), README, the experiment plan,
  the schedule (section 7 recomputed: about 236-243 h; Farzan's assignments removed), the run
  cards, the configs and the code (`seed_plan.py`, `choose_comparator.py`, `compare_stage`,
  `verdicts`, `cards`, `aggregate`, `report`, `probe_suites`). Tests: `tests/test_seed_plan.py`,
  `tests/test_compare_stage.py` and others updated.
- Found while implementing: H2 is exploratory as written (E3 `w8` seed 0 only); E2 seeds 1 and
  2 now wait for the futility check (they are main-tier seeds). Both are with the team.

## Iteration 68: 2026-11-08 (interactive)
- Stage / item: S06, RC-E1 section 3c, seed 2.
- `scripts/rescore_probes.py --exp E1 --seed 2` run here on CPU from Amir's saved outcomes (kept
  in the scratchpad, never committed): 7 committed rows identical, no row changed, 21 `op_*` rows
  added to `results/E1/nobudget/seed2/metrics.csv`. RC-E1 section 6, `docs/results/E1.md` and
  `E2.md` updated. Seed 1: no outputs; the amendment text for that case waits for Farzan's answer.

## Iteration 69: 2026-11-08 (interactive)
- Stage / item: S07 (pre-freeze additions, pre-registration section 11 item 13), S09, S10.
- The D07 correction (no exact fallback for channel groups; the 30-group check is a report).
- A1 at B2 in the 3-seed secondary tier: `seed_plan`, the comparison step (`E7_vs_A1`), RC-A1,
  the config, tests. A1 / A2 re-weight E7's per-finding effects (`unit_effects.csv`), tested
  on the tiny model.
- E10: registry, config, `scripts/check_tokenizer_match.py`, RC-E10 card and plan, tests.
- `docs/related_work.md`, the README positioning, schedule recomputed (about 234-241 h).
- A torch-only test (`test_the_real_configs_name_every_open_setting`) had been failing since the
  image side and `max_new_tokens` were set; updated to the real open settings.

## Iteration 70: 2026-11-08 (interactive)
- Stage / item: S07, the pre-freeze decisions (pre-registration section 11 item 14).
- Configs: finding weights filled from the RC-D1 counts; E7 scoring method; recovery 157 x
  2,500; budgets as decoder-byte fractions and the T4; E3 seeds; config notes confirmed.
- Code: the budget rule (`budgets.py`, `recovery.py`), H2 in the 3-seed tier (`seed_plan`,
  comparison step, RC-E3), `verdicts.combine_tests` and H1 on the pruning arms, the headline
  without ulcerative colitis, E2 against E0, RC-R1 with E1 seed 0, the PolypGen loader and
  overlap check (`data/polypgen.py`, `scripts/polypgen.py`); tests for each.
- Docs: pre-registration (every [team] item resolved, items 14 and section 12), README, inbox,
  schedule (three accounts, owners), team docs, run cards, related work, decisions log.

## Iteration 71: 2026-11-09 (interactive)
- Stage / item: S07, the freeze (approved 2026-11-08 by Soheil and Amir at commit 18f1b47).
- `frozen_on` / `frozen_by` / `commit` in `finding_weights.yaml` and the document; section 9
  marked done, section 10 opened for dated amendments; the three agent decisions accepted.
- RC-B0 set `ready` (attach `e2-seed0-adapter`); the tests that assumed an unfrozen table now
  check the frozen one and test the guard on an unfrozen copy.

## Iteration 72: 2026-11-11 (interactive)
- Stage / item: S06, RC-B0's first Kaggle attempt (commit 1f914d1) ran no step and still
  reported "all steps ok". Two runner bugs fixed; no frozen setting or result changed.
- Inputs: a manifest folder is a hand-off only if its kind is a hand-off kind and it is not part
  of the shared dataset (`inputs.classify_bundles`; RC-D1's `rc_d1_embed`, kind
  `near_duplicates`, is skipped with a note); the runner then attaches only the hand-offs the
  plan reads (`card_runner.select_handoffs`) and prints every other one as "ignored", so an
  extra hand-off (another seed's adapter) never stops a run.
- Outcome: `Session.ok` is false when no step ran or the run stopped at the input or
  environment check; the report prints "Outcome: FAILED: <reason>" and the exit code is not 0.
- Tests: a shared dataset with a `near_duplicates` sub-bundle, an extra unneeded hand-off, input
  and environment failures reported as failed.

## Iteration 73: 2026-11-11 (interactive)
- Stage / item: S11, the pandas float drift of the generated CSVs.
- One float format for every results and generated CSV (`utils/io.format_cell`: Python's
  shortest round-trip repr; `write_csv`, `write_frame`, `append_results`); the summaries no longer
  use `DataFrame.to_csv`; the pruning scores, effects and budget search use the shared writer.
- Reading: results cells are parsed with Python's correctly rounded `float()`, not the pandas C
  parser, which read some committed values one ulp off (pandas 3.0.5: 54602.917348027004 as
  54602.91734802701).
- `results/summary/all_rows.csv` and `by_arm.csv` regenerated: byte-identical under pandas 2.3.3
  and 3.1.1; their values now equal the committed run files exactly (9,642 of 9,642 cells; the
  old summaries differed in 1,415 cells by at most 1.7e-14 relative). No run file, paper table
  or verdict changed. Tests pass on both pandas versions.

## Iteration 74: 2026-11-11 (interactive)
- Stage / item: S06 RC-B0 done; S09 RC-G2 ready.
- Committed RC-B0's three results files unchanged (SHA-256 equal to the uploads):
  `results/E2/nobudget/seed0/efficiency.csv`, `efficiency_setup.json`, `environment.json`.
  RC-B0 section 6 filled: both peak readings 7,618,471,936 bytes (identical, within 3 %);
  state 7,509,246,624; decoder layers 5,549,543,424; vision 1,337,368,736; other 622,334,464;
  warm latency 0.9872 s; cold 6.70 s then 1.91 s (not a budget metric); the extra
  `E1_seed2_adapter` input ignored correctly.
- Budget targets by `budgets.target_value`: B1 6,786,040,422.4, B2 5,953,608,908.8, B3
  5,121,177,395.2 bytes (3 % bands in RC-B0 section 6).
- RC-G2's 30-group check implemented (D07 required it before `ready`): `ClinicalCriterion.
  exact_scores` (same probes and weights; the exact branch of `score` shares the helper),
  `stage.run_first_order_check` (30 seeded random channel groups, Spearman against the
  committed first-order scores, `first_order_check.csv` and `first_order_check:*` rows),
  `scripts/check_first_order.py`, RC-G2's last step. A report, not a gate. Tests.
- H2 flag in `docs/schedule.md` (conditional B3 arm seeds 1 and 2, about 6 GPU h); hours
  updated for the check (about 2.2 h; plan about 241-248 h). Ready: RC-G2, RC-E3 seed 0,
  RC-E4 seed 0, RC-E9, RC-E10 step 1.

## Iteration 75: 2026-11-11 (interactive)
- Stage / item: S08-S09 scheduling; RC-G2 in sessions.
- Reassigned (Soheil): RC-E3 seed 0 to Amir; RC-E9, then RC-E4 seed 0, to account 3; Soheil
  runs RC-E10 step 1 and RC-G2. `docs/schedule.md` (phases, accounts, loads: Soheil about
  65.8 h, Amir about 88.7 h, account 3 about 87.0-94.0 h, estimates) and the cards updated.
- RC-G2 in four sessions: `run_card.py --card RC-G2 --only <part>` (parts E5:magnitude,
  E5:activation, E5:taylor, E6, E7:scores, E7, E7:check); one hand-off per pruned run
  (`G2_B2_seed0_pruned_<run>`); `--only E7` / `E7:check` refused until E7's scores are
  committed; the teacher cache is needed only by sessions with a recovery. No full resume: a
  stopped run repeats its budget search (the recovery's resume state is not handed off).
  Kaggle session limit: 12 h per GPU session (secondary sources quoting Kaggle's docs;
  kaggle.com is not reachable from the agent's session). RC-G2 section 3 has the four cells,
  attachments, datasets to save and estimates (about 25 GPU h with the searches, about 1.4 h
  per search for E5 / E7 and 0.8 h for E6, from RC-B0's reading times).
- Datasets each account needs shared: `docs/schedule.md` section 7, "Datasets". Tests.

## Iteration 76: 2026-11-12 (interactive)
- Stage / item: S11 E10, RC-E10 step 1 done.
- Committed `results/smoke/RC-E10/tokenizer_check.csv` as reported (the bytes equal what the
  check's writer gives for those values): 5,238 cache ids, 0 differ; 9,991 of 10,000 answers
  re-encoded exactly (0.9991 >= 0.99); passed.
- `training.mode: offline_kd` in `configs/experiments/E10.yaml` (section 11 item 13 rule).
- Qwen/Qwen3-VL-2B-Instruct pinned at revision 89644892e4d85e24eaac8bacfd4f463576704203 (the
  hash Soheil gave; equal to the 2026-10-12 `sha_seen`) in its model config; the tokenizer
  check now reads `resolved_revision` like the model loader (it printed "@ None" before).
- RC-E10 ready for training, validation and benchmark (Soheil, account 1; `medcompress-data`,
  `e0-teacher-cache`; about 4-5.3 GPU h, estimate). Tests.

## Iteration 77: 2026-11-12 (interactive)
- Stage / item: S08 E9, RC-E9 out of memory in GPTQ (commit 262a4f1, T4 x2).
- `gptq_torch`: the dampening in place on the diagonal (no identity matrix), each (in x in)
  matrix freed as soon as the next exists (at most 3 alive instead of 5); `gptq_peak_bytes`.
  `gptq_quantize_decoder` frees each Hessian after its last user. The calibration inputs stay on
  the CPU and move to the GPU per forward pass. E9's teacher is loaded under per-GPU caps
  (`gptq_max_memory`, `load_model(max_memory=...)`) that keep room for the largest GPTQ matrix
  plus 1.5 GiB on each T4.
- Results unchanged: tests compare the new code with a verbatim copy of the old one (codes,
  scales and output error equal for single matrices at 4 and 8 bit, and every matrix of the
  tiny model's decoder: the E3 / E8 path). Expected E9 peak about 12.0-12.6 GiB per T4
  (estimate; RC-E9 section 6).

## Iteration 78: 2026-11-13 (interactive)
- Stage / item: S08 E9, RC-E9 attempt 2 out of memory on GPU 1 (commit 5a25147).
- Cause found offline: `from_pretrained`'s balanced placement put 8.40 GiB on GPU 1 (layers
  11-27, norm, `lm_head`), not the assumed 7.7 GiB (the teacher's architecture built without
  weights; its parameter count equals `parameters_stored`).
- New `compression/quantization/placement.py`: every module counted (`placement_units`), an
  explicit balanced device map under the caps (`plan_device_map`; teacher: GPU 0 7.92 GiB,
  GPU 1 7.53 GiB), printed with the bytes actually loaded; `pick_gptq_device` (own GPU, other
  GPU, CPU); `memory_report` per layer. `gptq_torch(device=, consume_hessian=)` under
  `inference_mode`; the decoder hands each Hessian to its last user; expandable segments for
  quantization cards.
- Results unchanged on the GPUs (tests against the old code); the CPU fallback (38 s per
  `down_proj`, measured here) can differ in the last bits and is logged. Expected peak about
  11.0 / 10.6 GiB (up to 11.9 / 11.5 GiB). Tests.

## Iteration 79: 2026-11-13 (interactive)
- Stage / item: RC-G2 session 1 failed (commit 5a25147): the scoring stage's student stayed on
  GPU 0, the recovery stage's load in the same process was offloaded ("Tensor.item() cannot be
  called on meta tensors").
- `run_experiment.py` runs every stage in its own process (`run_stages_in_processes`), so each
  stage starts on a clean GPU; the first failing stage stops the run with its exit code.
- `load_model`: `gpu_memory_check` before every load (frees this process's cache, prints each
  GPU's free memory, refuses above 1.5 GiB in use); `explicit_device_map` (never "auto": one
  GPU `{"": 0}`, several an explicit balanced plan of every module, `placement.plan_for_model`;
  CPU / disk entries refused); `require_on_gpu` after the load and after the adapter (any
  parameter on CPU or meta, any meta buffer, any CPU / disk map entry is refused). Also in
  `load_trained_student` and `load_run_model` (pruned and quantized models). A refused load ends
  the stage with exit code 6.
- Audit: the cards that ran several stages in one process (RC-E3, RC-E4, RC-E8, RC-E9, the
  pruning runs E5-E7 and A1-A6) are all covered by the change; RC-E10 and the test
  evaluations were already separate processes. RC-E3 seed 0 at 262a4f1: the check is in its
  card, section 5b.
- Tests (CPU and torch).

## Iteration 80: 2026-11-13 (interactive)
- Stage / item: RC-E3 seed 0 failed in the first w4 Cholesky factorization at d2322fa.
  Calibration already cast inputs to FP32. Explicitly keep the running average and product
  in FP32 and report non-finite Hessians with the matrix names and input bounds.
- Add a per-linear calibration diagnostic and log any finite-Hessian damping retries in the
  run metrics and checkpoint manifest. Cover FP16 overflow, NaN inputs, dead columns and
  successful retries with synthetic tests.
- RC-E9 attempt 3 finished quantization at 54b5b6d before evaluation ran out of memory.
  Reuse the verified hand-off and start validation, benchmarking and test evaluation in
  separate processes using the explicit teacher placement.

## Iteration 80: 2026-11-13 (interactive)
- Read 427c3ce first (Soheil's GPTQ work: float32 Hessian accumulation with a finiteness check,
  Cholesky retries with damping up to 0.1 logged as deviations, RC-E9 resume steps, the GPTQ
  input diagnostic). E3 diagnostic confirmed by Soheil: float32 accumulation kept.
- RC-G2 session 1 (exit 6 in stage 05): the stage held its first student while the search
  loaded another. `loading.release_model` moves a copy's tensors to the meta device (frees the
  GPU memory even if a stray reference survives), used for the base copy and after every
  footprint measurement; tests check that no two copies are alive at any load. Audit: the other
  stages load one model each (04 scoring incl. E6 and E7, 03 quantize incl. E8 and E9, 02
  training incl. E4 and E10, 06, 07, the 30-group check); the teacher-cache reader reads NumPy
  files on the CPU.
- RC-E9 resume (exit 5): hand-offs record their own run's settings (`card_runner.run_config`);
  hand-offs of E0 and E9 compare the teacher's settings (`bundles.compat_keys`); a quantized
  checkpoint is checked against its parent before use (`ptq.verify_against_parent`,
  `start_from`), printed. The existing `e9-seed0-quantized` is verified on Kaggle by that check.
- New RC-SMOKE card: `scripts/smoke_cards.py` and `medcompress/smoke.py` run the real stages of
  every card still to run with tiny settings (smoke-only keys under `smoke.`, refused with the
  repository's results root), two lanes on the two T4s, PASS / WAIT / FAIL table with per-load
  and per-stage peaks. `run_card.py` refuses a gated card until it is in
  `docs/runs/smoke_passed.yaml`. Tests.
- RC-E3 seed 0 at 427c3ce: NaN Hessian at layer 0. Reading: the error's min / max are running
  bounds over all 128 examples and one non-finite token makes all 4,194,304 entries NaN; the
  diagnostic had covered examples 1-4 only. `collect_hessians` now names the calibration
  examples with non-finite inputs (no number changes); `scripts/check_gptq_inputs.py` runs stage
  03's capture over all batches with a step-by-step trace and a comparison with the model's own
  forward; tiny-model tests show the capture equals the own forward exactly and a NaN example is
  named. RC-SMOKE runs E3 layer 0 (w4, w8) with all 128 examples. The handling of a non-finite
  example is a team decision (RC-E3 section 5c).

## Iteration 81: 2026-11-13 (interactive)
- RC-E3 root cause (Amir, `check_gptq_inputs.py` at 9113632): 2 of 128 calibration images give a
  non-finite fp16 vision tower output (pixel values finite). Amendment of 2026-11-13 (Soheil and
  Amir; pre-registration section 10, decisions log, D07, D08, README): such calibration images
  are replaced by the next eligible image of the same seeded order (nested, stratified).
- Code: `make_calibration_subset(exclude=...)` (unchanged without exclusions);
  `data/calibration.py` (the rule `find_replacements`, `forward_is_finite`, the committed file
  `results/calibration/seed<k>_replaced.csv`, `calibration_set`, `require_check`); stages 04, the
  30-group check, 03 (student or teacher) and `check_gptq_inputs.py` read the cleaned set and
  stop without the check (`calibration_check.required` in `configs/base.yaml`);
  `scripts/check_calibration.py`; `models/vision_only.py` and `scripts/scan_vision_finite.py`
  (the fp16 vision tower alone on every split, student and teacher, one T4). RC-CAL0 card; the
  test-image proposal is in it. RC-SMOKE runs the seed-0 check first. Tests (tiny model, injected
  non-finite example; the vision tower alone equals the full model's).

## Iteration 82: 2026-11-13 (interactive)
- Second amendment of 2026-11-13 recorded (Soheil and Amir; before the RC-CAL0 scan results and
  any test evaluation): test images (filtered and unfiltered internal test, later PolypGen) whose
  fp16 vision tower output is non-finite for the student or the teacher are dropped for every arm
  before any test evaluation; committed list, count reported next to the test sizes.
  Pre-registration section 10, decisions log, README, RC-CAL0, RC-R1, RC-X2. Still to come
  (agent): the code that leaves the listed images out of the test splits, before RC-R1.

## Iteration 83: 2026-11-13 (interactive)
- RC-SMOKE at 9113632 (125 min): passed RC-G2, RC-E8, RC-E9, RC-E10, RC-R1, A2, A3 (recorded in
  `docs/runs/smoke_passed.yaml`; RC-G2 and RC-E8 also wait for RC-CAL0's calibration file).
- E4: the QAT layer as one autograd function that keeps only its input and references to small
  state; the quantized weight is rebuilt in the backward (bit-identical output and gradients;
  no weight-sized tensor per layer kept). Expected peak about 13-14 GB.
- Disk: `utils/disk.py` (free-space check before every large save, exit code 7; hand-offs
  hard-link their files; the runner drops the checkpoint-side names after the export); the
  smoke deletes each job's checkpoints once nothing reads them and logs disk per stage; the
  worst case per card session is in `docs/schedule.md`.
- The smoke's unit cap keeps whole layers (`stage.whole_layers_within`); the real 3B grid (built
  without weights, 3,754,622,976 parameters) covers every MLP channel in the gates (test).
- A5 `kl`: layers and KV groups only, scored exactly (D07); the KL check reads only the scored
  unit types.
- `smoke_cards.py --card` pulls in the calibration check and the jobs a job reads. RC-E10's
  production cell is in its card.

## Iteration 84: 2026-11-13 (interactive)
- RC-CAL0 part B committed: `results/calibration/seed0_replaced.csv` (SHA-256 checked equal to
  the upload). Student: 4 of 260 replaced, the first 256 finite; teacher: 0 of 128, so E9's
  quantized hand-off stands (RC-E9, RC-CAL0 section 6).
- Clarification of 2026-11-13 (Soheil and Amir): A5 `logprob_drop` runs on layers and KV groups
  as its own B2 run (D07, pre-registration section 7); `SAME_AS_E7` is `A4:n128` only; RC-A5 runs
  both variants; A5 `logprob_drop` takes E7's exact scores of its units (`stage.subset_source`,
  no model loaded); RC-SMOKE runs it end to end after E7. Schedule: about 3 h more plus a budget
  search. Tests.

## Iteration 85: 2026-11-14 (interactive)
- RC-CAL0 part A (Amir): teacher 0 non-finite images anywhere; student 2 / 390 val, 5 / 512 test,
  8 / 968 unfiltered test, 24 / 4,513 train, all first at vision block 31. Recorded in RC-CAL0
  section 6, with the training note (same order as E2's 16 skipped updates, fewer than the ~50 a
  full failure of these images' pool rows would give).
- The test rule in code: `data/nonfinite.py` (every row of a listed image goes; counts written as
  rows), applied in the evaluation before the model loads; test evaluations refuse without
  `results/data/nonfinite_drop.csv` (`nonfinite_drop.required`); `scripts/make_drop_list.py`
  builds the list from the two scan files. New sizes: 507 and 960 test images. The scan files did
  not arrive, so the list is not committed yet.
- Validation: `scripts/check_val_nonfinite_use.py` (CPU) checks the free-text set, the only use
  that could hold the 2 images; proposal in RC-CAL0 section 6. RC-R1 leaves `smoke_passed.yaml`
  until it smokes again with the drop. Tests.
- 2026-11-14: `results/data/nonfinite_drop.csv` built with `scripts/make_drop_list.py` from the
  re-attached scan files and committed (5 filtered-test, 8 unfiltered-test images; the teacher's
  list is empty; SHA-256 7486212f...).


## Iteration 86: 2026-11-14 (interactive)
- RC-E10 committed unchanged (account 3, c6c7cbd; four files byte-identical to the attached
  ones); section 6 filled; the revision Qwen/Qwen3-VL-2B-Instruct @ 89644892... was already
  pinned. Summaries regenerated, identical on pandas 2.3.3 and 3.1.1.
- Reduced RC-SMOKE (a237c5c): RC-E3, RC-E4, RC-A4, RC-A6 added to `smoke_passed.yaml`; E7's
  stage 05 killed with exit -9 (host RAM), so RC-A1 and RC-A5 wait.
- RC-G2 session 3 OOM in E7's first-order pass: per-layer recomputation in the backward pass,
  weights checked frozen, memory logged; exact effects saved and resumed. Host RAM: memory lines
  at every load and release, the release frees host memory, no hub requests after the first
  load, a 15-load test; the smoke samples each stage's RSS and has `--sequential`. Recovery
  records its skipped updates. RC-SCALE (`scripts/scale_check.py`): six heavy steps at full size
  for a few steps, failing on growth. Tests.
- E10 at 4 bit: registry `E10Q` (GPTQ `w4` of the merged 2B, seed 0), its config, the 2B's own
  calibration check (model `e10`), card RC-E10Q and a smoke job; the comparison step writes
  `E10_vs_matched_pruned_seed0` and `E10Q_vs_E8_seed0` (nearest measured peak memory,
  descriptive). The arm set and the E8 rule are flagged for the authors. Tests.
- E10's comparisons confirmed by Soheil and Amir (2026-11-14): E5, E6, E7 only, nearest E10's peak
  memory; E8 at the budget nearest E10Q's peak memory; descriptive, outside H1-H4. Recorded as the
  clarification of 2026-11-14 in pre-registration section 10 and in the decisions log.
- RC-SCALE at 48097bd: e7 first-order, GPTQ and the recovery's GPU memory flat; the recovery's host
  RSS 23.6 GiB (27.53 at the save). Cause: each teacher record kept its shard's arrays; fixed in
  the cache reader. The pruned model is saved one tensor at a time and loaded to the GPU. Harness
  fixes for budget_search, e4_training, e9_eval. Skipped updates (8 of 20, updates 1-7 and 11)
  kept per the authors' decision; E4 records them; appendix table `appendix_updates`. The drop
  list rebuilt from the re-sent scans is identical to the committed one. Tests.
- RC-SCALE second run (2846e81): recovery host RSS 2.7 GiB (8.0 at the save), E4 and E9 flat;
  budget_search failed again in the check's measurement loop (not blocking, per Soheil);
  `MEDCOMPRESS_LEFTOVER` diagnostics after each measurement and in a refused load. RC-E3 seed 0 set
  to `ready`.

## Iteration 87: 2026-11-15 (interactive)
- RC-G2 session 1 at 2846e81 refused at stage 05's first budget-search load: 0.59 GiB live, the rest
  this process's own allocator cache. The guard now judges live tensors and memory outside the
  process's allocator; the release clears hooks and loose tensors, synchronizes, empties the cache,
  prints allocated / reserved and the largest survivors once. The 15-load test checks live tensors
  too. RC-SCALE `budget_search` now runs 14 measurements and fails on live memory after a release.
- RC-G2 session 3 rerun (Amir, 9069603): E7 seed 0's six score files committed unchanged
  (SHA-256 checked); section 6 filled. Protected layers: the code protects whole-layer removal
  only; a B2-sized removal would take 41 of layer 35's 86 MLP groups. Raised as an open question
  before session 4.

## Iteration 88: 2026-11-15 (interactive)
- RC-E3 seed 0 (account 3, 14f69c9): 18 files committed unchanged; section 6; hand-offs
  `e3-seed0-handoff` and `e10-seed0-adapter` recorded.
- Protected layers: the current reading stands (clarification of 2026-11-15); methods text; every
  pruning run records `removed_units_in_protected_layers` (appendix table).
- Efficiency: replaced fp16 modules freed during the swap; the meter subtracts memory that is not
  the model's from the peak; logical `num_parameters`; `--only benchmark` for RC-E3 and RC-E9.
  Kernel options from the GPTQModel 7.6.0 source written for Soheil (no change).
- Budget search: footprints on a fresh process's footing; stage 05's 1 % level check against E2's
  reference; the same in RC-SCALE. The smoke can run one job (`--job E7`). Tests.

## Iteration 89: 2026-11-16 (interactive)
- Committed unchanged: RC-E3 seed 0's re-measured benchmark (3 files), RC-G2 session 1 (18
  files and the run report), RC-E9 (6 files; its peak flagged until re-measured). Sections 6.
- One hand-off dataset per RC-G2 session; a test that a combined dataset's folders are found by
  manifest. Kernel kept; budget rule stated in the methods; `budget_match.tex`.
- Non-finite recovery steps: `scripts/check_nonfinite_steps.py` (CPU) and `recovery_steps.json`.
  Footprint jump: the scale check's slicing of a removal set; B1 not at risk; the check now
  measures prefixes of the order. Tests.

## Iteration 90: 2026-11-16 (interactive)
- Amendment of 2026-11-16: no unit of layers 0, 1 and 35 is removed, for every arm (section 10).
  `removal_order`, `validate_removal_set`, stage 05's guard, `removal_by_layer.csv`; protected
  layers now found from every unit type (A6 `heads_channels` protected nothing before). Capacity
  of layers 2-34: every arm reaches B3. Session 1's B2 files moved unchanged to
  `results/superseded/inner_units_removable/`; appendix table. Reruns planned on three accounts.
- RC-E9's benchmark re-measured (7,351,677,856 bytes) committed unchanged. Tests.

## Iteration 91: 2026-11-17 (interactive)
- Amendment of 2026-11-17 (section 10): the pruning design locked. E5 removes only 128-channel
  MLP groups, the same k from every unprotected layer (`pruning.removal.allocation: uniform_mlp`),
  with a search over k; E5R (random scores) and E7U (E7's scores) added, exploratory, B2 seed 0,
  RC-G2 session 5; E7, E6 and A1-A6 stay global. Decision file
  `docs/decisions/pruning_design_2026-11-17.md`.
- `recovery.search_budget` serves stage 05 and the offline replay (`scripts/replay_removal.py`,
  committed output in `results/replay/`; estimate within 0.5 % of session 1's measured drops):
  every arm reaches B3; k = 13 / 29 / 46 at B1 / B2 / B3.
- E7U reads E7's scores (`pruning.scores_from`); stage 04 never scores for it. A recovery resume
  state of another removal set is refused. E7's check adds the fit of the exact effect on the
  estimate and the B2 substitution (`--followup-only` on CPU). An attached pruned model whose
  recorded units differ from the committed `removal.json` (an earlier design's hand-off) stops the
  card and the evaluation instead of being reused. Tests.

## Iteration 92: 2026-11-18 (interactive)
- Stage 06 out of GPU memory loading a pruned model (RC-G2 session 5, E5R at 5aa8c69; the smoke's
  stage-06 peaks 14.09 GiB): replaced projections stayed allocated and the whole state dict was
  built on the GPU. The surgery frees what it replaces or drops; `load_pruned` streams the weights
  one tensor at a time with strict checks and logs the memory. Why session 1 passed: an estimate
  of 13.80 and 13.12 GiB against E5R's 15.34 GiB. Tests (a streamed-load memory bound, strictness,
  freeing).
- Hand-off links tolerate a concurrent creator. RC-G2 resumes from saved pruned models: stages 04
  and 05 skipped when the model and its committed stage-05 results match. Cells for the full-size
  check and the resume sessions (RC-G2 section 3).

## Iteration 93: 2026-11-19 (interactive)
- Committed unchanged (SHA-256 checked): E5 magnitude B2 seed 0's stage-05 files (RC-G2 session
  1, 6 files) and E5R's (session 5: 5 files at B2 and its 3 scoring files). E5R's `removal.json`
  was missing from the archive; asked for. Both at k = 29, footprint 6.105e9 (+2.55 %); E5
  magnitude's removal equals the offline replay's. Summaries regenerated (identical on pandas
  2.3.3 and 3.1.1). Sessions 2 and 4 running at 3aa4ecb as full runs.

## Iteration 94: 2026-11-20 (interactive)
- Committed unchanged (SHA-256 checked): RC-G2 session 1 resume (E5 magnitude 06/07) and new (E5
  activation), session 2 (E5 Taylor, E6), session 4 (E7, the 30-group check): 46 results files
  and four run reports. Summaries regenerated (identical on both pandas versions).
- Gate 2 (`docs/results/GATE2.md`): comparator E5 magnitude by (iii); E7 below it on (ii); the
  futility rule stops the main tier after seed 0. RC-E5, RC-E6, RC-E7 `ready` for seed 0 (B2 test
  evaluations); cells for them.

## Iteration 95: 2026-11-20 (interactive)
- Amendment of 2026-11-20 written and committed first (section 10; decision file): exploratory
  additions A (silent collapse, re-calibration cost, the mask audit at the operating threshold),
  B (what each method forgets) and C (AWQ `awq_w4`), before any test-split result of a pruned arm.
- E5R's `removal.json` committed unchanged (checked against its scores).
- A and B built (CPU; card RC-EX1); the evaluation saves the mask-audit margins; `save_outcomes.py`
  for earlier runs; RC-R1 exports E1's test outcomes. C: E3 `awq_w4` through GPTQModel 7.6.0's AWQ
  with `AwqTorchLinear` (runs on a T4), checked end to end on CPU; smoke job and scale check `awq`.
  Tests.

## Iteration 96: 2026-11-23 (interactive)
- Committed unchanged (SHA-256 checked, verified by file list and row counts only; no test number
  read): RC-E5 seed 0's B2 test evaluations (magnitude, activation, Taylor), RC-E6's, and RC-G2's
  E7U in full (removal set equal to the 29 lowest E7 scores per layer). Summaries rebuilt
  (identical on both pandas versions).
- Outcome bundles keyed by their runs (analysis reads by run path, a differing duplicate stops
  it; a session running a subset names its bundles by it); the AWQ symmetric grid recorded as
  decided; RC-R1 scores E0 on validation first and its smoke checks the non-finite drop; cells
  for RC-R1 and for the E5R / E7U test evaluations.
- FBR amendment (section 10, 2026-11-22) committed and pushed before any FBR code; then built:
  the recipe with the exact paired-margin gradient, the probe schedule, the rebuild from
  `removal.json`, E2's margin cache, the probe-answer pass, the cross-fitted diagnostic and the
  pilot's gate; card RC-FBR. Tests.

## Iteration 97: 2026-11-24 (interactive)
- Committed unchanged (SHA-256, file list and row counts; no test number read): E5R's resume (4
  files), RC-E7 seed 0's B2 test (2), E3 `awq_w4` (6). AWQ's higher peak traced to
  AwqTorchLinear's on-the-fly dequantization through int64 temporaries (0.643e9 bytes live for
  a 2,048 x 11,008 projection, measured on CPU); its resident state equals `w4`'s.
- FBR: clarification of 2026-11-24 committed before any training (E2 never starts with "yes";
  the pooled margin with no chosen token; the template's "yes" / "no" as targets; the
  pre-registered parser; plain-answer changes read as format). Cell (ii) prints the diagnosis.
- RC-R1 smoke: the teacher adapter is passed when attached (tested); the smoke now names missing
  hand-offs per job. Phase B: A-series export outcomes, E10 / E10Q gain test evaluations, E4
  pauses cleanly and resumes from a hand-off; sessions page with every cell.

## Iteration 98: 2026-11-25 (interactive)
- Committed unchanged: RC-R1 part 1 (E0), E5R and E7U B2 tests. RC-R1's smoke pass and the
  phase-B smoke S0 recorded; E8, A1-A6, E4, E10Q ready.
- RC-R1's E1 failure (tied 3B student split over two T4s) fixed: per-step GPUs, a planner refusal,
  a smoke exposure check, a resume that skips E0. Cell (c).
- Lesion-mask audit: non-finite masked images (E5R 1 / 3 / 15 probes); a NaN pass counts as a
  flip when the original answer was "yes". Sensitivity rule recorded first (note of 2026-11-25),
  then its code; FBR skips an update with a non-finite E2 margin.

## Iteration 99: 2026-11-25 (interactive)
- Committed unchanged: RC-R1's resume (RC-R1 done), G3 (E5 activation B1), G9 (E7 B1), FBR
  cell (ii)'s E2 diagnosis.
- E2 answers in the dataset's style ("evidence of ..." / "No evidence of ..."): the plain
  answer's sign is not a yes/no answer for it. Note of 2026-11-25 committed first (with a
  correction before any use), then the native-format readout, the first-token table, the
  training-pattern check; methods text; RC-EX1 cell (c).

## Iteration 100: 2026-11-26 (interactive)
- FBR cell (iii): updates 1-5 skipped. Cause from the code: the paired term's margin gradient
  was taken at the full loss scale, then multiplied by the small pair weight, so it overflowed
  fp16 while the other terms did not. Note of 2026-11-26 committed first.
- Fixed: the scaled pair weight inside the gradient (tested equal in fp32), scale-only retries
  (both arms), every skipped update logged with its cause, E2's non-finite probes replaced by
  the next unused image of their stratum. The smoke checks the pilot's inputs.
- Registered recovery: skipped for scale alone only in E6 B2 (updates 1-3); results stand.
- Card RC-FBR cell (iii-b) written; the pilot waits for it.

## Iteration 101: 2026-11-28 (interactive)
- Committed unchanged: G1 (E5 magnitude B1), G4 (E5 activation B3), G6 (E5 Taylor B3), G10 (E7
  B3). Scale-only skips in the registered recovery: G4 1-2, G6 1, G10 2 (addendum to the note of
  2026-11-26).
- Budget band: on the search footprint (section 4, D07, amendment of 2026-11-17); every arm
  inside. The stage-07 peak, same function and protocol on the recovered model, is above target
  x 1.03 for E7 B1, E5 activation B3, E5 Taylor B3 (at most 0.012 %). Note of 2026-11-28 first,
  then the flag in the budget-match table, the main table and the methods text.

## Iteration 102: 2026-11-29 (interactive)
- Committed unchanged: G8 (E6 B3; scale-only skips 1-3), Q1 (E8 B2). Benchmark dagger in the
  appendix tables listing B1 / B3 runs.
- Native readout: the training check stopped at 44.9 % unparsed; presence-question set and a
  candidate parser fixed before their result (training answers only); readout blocked in code
  until the final parser is recorded; RC-EX1 cell (3f). E7 / E7U: 0 of 681 validation answers
  unparsed by the pre-registered parser (exploratory note).
- Infrastructure: `save_dataset.py`, `run_card.py --save-dataset`, `results_<label>.zip`, per-run
  report names; cells updated; the real Kaggle layout test is a cell (not run here).

## Iteration 103: 2026-11-30 to 2026-12-01 (interactive)
- Committed unchanged: G2 (E5 magnitude B3, flagged), P2 (A2), P3 (A3), P9 (A6 layers only).
  A6 shares 2 of its 10 layers with E6 B2; A3's mix as registered (no per-parameter division).
- RC-FBR cell (iii-b) passed (cause confirmed, 20 of 20 effective, cache v2); pilot cells given.
- `save_dataset.py`: 403 for a new name read after a login check; token login; client pinned.

## Iteration 104: 2026-12-02 to 2026-12-03 (interactive)
- Parser check passed (presence set 0.4 % unparsed). Addition of 2026-12-02 committed first: final
  parser = supported candidate rules + `presence_of` (from training answers only), six zero-match
  rules dropped, polyp-only presence set as a limitation. Then the code: `parse_native` is the
  final parser, the readout unblocked, the check reports the final coverage, and
  `scripts/native_readout_val.py` + RC-EX1 cell (3g) for FBR cell (i)'s validation answers.
- Committed unchanged: G5 (E5 Taylor B1), P5 (A4 n64). No scale-only skips; both inside the band.
  P6a (A4 n256 scores, 3,204 units) committed unchanged; P6b reuses them (fingerprint checked
  on CPU); P6b's cell given. P1's log confirms the GitHub 504 at the clone (nothing ran).
- Every Kaggle cell retries `git clone` three times and stops with a clear line (P1: GitHub 504);
  RC-EX1 cell (3f)'s stray quote fixed (why its zip was missing).
- FBR pilot (four arms, validation) committed unchanged: 154 of 157 updates effective in each
  (35, 47, 92 skipped in all). `folds: 2` in the logs is the input check's, not the gate's (3
  folds from the label counts). The gate needs the `fbr-pilot-*` datasets, the registered
  arms' validation outcomes (not in any known dataset: RC-FBR cell (v-a)) and
  `fbr-probe-answers-acc3`; cell (v-b) runs it. Report rows carry the native-format readout.
  P9's repeat run recorded (RC-A6, methods text). Second amendment (the reading of the pilot
  and the follow-up, applies only if the gate passes) committed before the gate runs. The
  pilot's missing 114th metric is `lesion_mask_margin_effect` (NaN, as in every 3B arm).

## Iteration 105: 2026-12-04 to 2026-12-05 (interactive)

- FBR gate report: the audit's sensitivity version of the note of 2026-11-25 (union over the
  gate's arms dropped, recomputed beside the as-written audit; report only, verdict unchanged,
  tested), committed before cell (v-b) runs.
- P1 (A1 B2; the real run at 0796190), P4 (A4 n32), P8 (A5 kl), G7 (E6 B1), X1 (E10 test)
  committed unchanged (SHA-256 checked; file lists and row counts only). P8's benchmark peak
  flagged (+0.0006 %); the ablation table now marks flagged arms with the dagger. Scale-only
  skips P8 update 6, G7 updates 1 and 2 added to the addendum. A5 kl's unit types recorded in
  its card and the methods. The E4 resume wording fixed: from T2 on attach only the previous
  session's dataset `e4-seed0-s<n-1>`; T2's cell in the session page.

## Iteration 106: 2026-12-06 (interactive)

- Z1 (RC-E10Q, 2026-12-05) stopped at the card's input check: `run_card.py` checked attached hand-offs
  against `base.yaml` (the 3B). Now each hand-off is checked against the configs of the steps
  that read it; outcomes compare the student with their writer's pinned config (RC-C1). Card
  table generated from the plans: RC-E10 (resume) and RC-E10Q were affected, every 3B card
  unchanged. The smoke does not run the card check (recorded); `tests/test_handoff_readers.py`.

## Iteration 107: 2026-12-06 (interactive)

- The research lead confirmed the outcomes rule (84fb282). RC-C1's arms are one list in
  `src/medcompress/comparison_arms.py` (28: E0, E2, E3-E8 by variant and budget, A1 B2, E10,
  E10Q); stage 09 stops before computing anything if one lacks seed-0 test outcomes, naming it
  and its dataset (exit 5). The card's needs text is built from the list; tests check it
  against the registry, the needs text and RC-C1 section 2a.
- `scripts/check_outcomes.py`: a run's probe-suite test rows recomputed from its saved outcomes
  and compared with the committed files (counts and the largest difference only; stops above
  1e-9). Cell X1b runs it, then re-packs X1's files as `E10_seed0_outcomes`.

## Iteration 108: 2026-12-06 (interactive)

- Z1 (RC-E10Q, Amir) and P6b (A4 n256 at B2, Amir) committed unchanged, SHA-256 checked, row
  counts only; summaries and paper tables regenerated (byte-identical on both pandas versions).
  P6b: no flag, no scale-only skip; RC-A4's pass criteria met for seed 0.
- E0 on RC-C1's list confirmed by the research lead (decisions log, `comparison_arms.py`, RC-C1
  card). E8 at B1 and B3 named by their planned datasets.
- Z1's report names b82fbf9, whose card check refuses E10's adapter deterministically; recorded
  as open in the RC-E10Q card (HEAD only is recorded; ceabefc was on GitHub 66 min before Z1
  started).
- `docs/runs/SESSIONS_2026-12-06_seed0_completion.md`: every remaining seed-0 run by account,
  with inputs, estimates, dataset names and cells (a passes cell for RC-EX1 sections 3b and 3e).

## Iteration 109: 2026-12-07 (interactive)

- P7 (A5 logprob_drop B2), P10 (A6 heads and channels B2) and E4 T1 committed unchanged, SHA-256
  checked, row counts only; summaries and paper tables regenerated (byte-identical on both pandas
  versions). No flag, no scale-only skip in P7 / P10. P10's removal is E7 B2's minus one channel
  group.
- E4: skipped updates (at least 8 of 9 for the scale alone), pace (about 2 min per update) and
  saving answered in the RC-E4 card; corrected estimate about 19 more GPU h.
- FBR gate committed (validation only; passed); sampling-only carried forward; the follow-up
  confirmed with margin coefficient 0 (pre-registration section 10, confirmation of 2026-12-07;
  decision file section 16), committed before the follow-up code.
- The follow-up's code (the E2 path, tests with the validation thresholds, the adapter hand-off
  with its reload check, the CPU rebuild check) with tests; its cells and the corrected plan in
  `docs/runs/SESSIONS_2026-12-06_seed0_completion.md`.

## Iteration 110: 2026-12-07 (interactive)

- abcfa39 and 6a11d3b accepted; the follow-up's reload tolerance approved by the research lead
  (decision file 16.4, code, page).
- A6 heads and channels labelled "nearly repeats E7" in the ablation table
  (`report.NEAR_REPEATS_OF_E7`, a test) and the results text; tables regenerated, identical on
  both pandas versions (only the label changed).
- Schedule and E4 changes on the completion page, the 2026-11-24 page and the RC-E4 card: E8 B1 /
  B3 to Amir; F1 on account 3 now; Soheil's order PS2 + T2, F0, T3; E4 stop 9.5 h from T3 on.

## Iteration 111: 2026-12-08 (interactive)

- E4 T2's failure (exit code 5 before training: the card copied the resume hand-off and stage 02
  refused the copy) fixed: steps do not copy a resume hand-off the card attached in the same
  session (`bundles.attach_handoff`, `bundles.attached_in_session`); tests through `run_card.py`
  and the steps' own input check (`tests/test_resume_attach.py`); RC-E4 card, both session pages.
- T2 is now the long session (9.5 h), then a final session; X1b recorded (check passed, save to
  rerun with the Secrets on).
- Cell (3g)'s native readout on validation committed unchanged (20 files; 32 readout rows, 48
  first-token rows); RC-EX1 card notes (format effect, UC uninformative in the native format in
  E2 already, E6's collapse on oesophagitis).

## Iteration 112: 2026-12-08 (interactive)

- Reviewed the research lead's two chained cells for Amir against the code; notebook A corrected
  (the clone's results reset at each row's start, shown with a stub dry run; a hard stop 10 min
  before the 12 h; the decoding's status in the summary); notebook B unchanged. Both cells and the
  chained option for the other rows on the completion page, section 6.
- Plan corrections: no `g2-b2-seed0-pruned-s2b`; owners from the logs; PC1 without
  `e5r-b2-test-outcomes`; `e7-b1-seed0` rebuilt from G9's notebook version (RC-E7 card); the rule
  "one notebook per run" in the team setup; a note on RC-G2's cell (c).

## Iteration 113: 2026-12-08 (interactive)

- E5R's test outcomes: option (a) (research lead), (b) as the fallback. Cell X3c on the
  completion page: downloads the section 3c notebook version's `outputs/<EXP>/B2/seed0/`, checks
  both test files against the committed rows (`check_outcomes.py`), exports and verifies the
  outcomes hand-off (test files only) and saves `e5r-b2-test-outcomes`; two lines changed for
  `e7u-b2-test-outcomes`. Dry run with a fake Kaggle client (three download layouts, E7U, and the
  stop paths); the check-script test now covers E5R and E7U at B2 and the hand-off export.
- The account that ran section 3c is not recorded (card, logs, results files); the page names
  where to look first, as an inference. X1b's and PS2's `DATASET OK` lines recorded.

## Iteration 114: 2026-12-09 (interactive)

- Recorded (validation and exit codes only): F0 passed (FBR card and completion page; the
  Huber term's absence from the loss checked against `fbr.py`); F2-F9 assigned as the research
  lead set them; PS1, PC1, PC2, PS2 done (validation largest difference 0; PC1 / PC2 datasets
  being re-saved; corrected 2026-12-27: PC2's re-save failed); `e7-b1-seed0` and `e7-b3-seed0` confirmed complete by PS1's input check.

## Iteration 115: 2026-12-09 (interactive)

- Reviewed the research lead's three chained follow-up notebooks against `fbr_followup.py`,
  `fbr_rebuild_check.py` and `export_handoff`: guard, folders and arguments right (the check's
  arguments run here to the input check, exit 5); changed: rebuild check inside its row (CPU
  kept, GPU offered), hand-off removed after `DATASET OK`, both input datasets required by name,
  never run a chain twice. Section 5, the order and the FBR card brought in line. Dry run with a stub python and a fake clone (all three cells,
  a failed rebuild check, a failed model). Completion page, section 7.

## Iteration 116: 2026-12-09 (interactive)

- Committed unchanged (SHA-256, file lists and row counts; no test number read): E8 B1 and B3
  (12 results files, 2 reports), F2 and F3 (8 files, each row's own label folder), E4 T2's report
  (as `run_report_RC-E4_seed0_s2.md`). Summaries regenerated (tables and `results/summary/`; byte
  identical on both pandas versions; the figures, unchanged in git since 2026-11-16, left as
  they are).
- E10Q against E8: E8 at B3 by the rule. E4 T2's skips: the 2 new ones non-finite. RC-C1 arm
  list (card and `comparison_arms.py`) updated for E8's datasets.

## Iteration 117: 2026-12-11 (interactive)

- Records only: E8's datasets (B2 is `stamir/e8-b2-seed0`, Q1's), notebook A's and PA1-PA3's
  passes datasets, PC1's and PC2's re-saves (corrected 2026-12-27: PC2's failed); RC-C1's arm list (card and `comparison_arms.py`);
  RC-EX1's input table. The completion page's section 1 lists what RC-C1 and RC-EX1 still lack.

## Iteration 118: 2026-12-13 (interactive)

- The amendment of 2026-12-13 recorded before any run (pre-registration section 10, item 12.6
  pointer, decision file, decisions log). H2's arm at B3 confirmed with the code: E5 activation
  (the matched budget of E3 w8 is B3; ranked by rule (iii)).

## Iteration 119: 2026-12-13 (interactive)

- Code of the amendment: the cards read `configs/preregistration/amendment_2026-12-13.yaml`
  (seeds 1 and 2 of RC-E2, RC-E7 B2, RC-E5 magnitude B2; every other seed-1 or seed-2 card
  still refused); RC-E2's amended seeds score their own tests and run the calibration check;
  the E5 activation B3 seed-0 rerun runs `scripts/h2_rerun_check.py` (the committed rows from
  git `HEAD`, the rerun's files moved to `results/exploratory/rerun/`);
  `check_saved_outcomes` takes another committed root and a tolerance. RC-C1 after the futility
  stop: `_3seed` rows, `<arm>_vs_own_seeds` (seed means, SDs, the yardstick's spreads),
  `within_noise:` rows; no verdict reads them. Tests for each. Four notebooks in two rounds
  (session page of 2026-12-13), the helpers simulated with a stub.

## Iteration 120: 2026-12-13 (interactive)

- The research lead confirmed the yardstick as proposed; recorded as fixed before any seed-1
  or seed-2 outcome existed (pre-registration section 10, decision file, decisions log,
  `YARDSTICK_RULE`), with the note that a 3-seed range is a rough, descriptive spread.
- Checked: the RC-E2 calibration step finds the adapter trained in the same session (the
  hand-offs are exported only after every step).

## Iteration 121: 2026-12-13 (interactive)

- PolypGen part B and the scoring card RC-X2S, synthetic tests only (`tests/test_polypgen_external.py`):
  the frozen set and its digest, hashed ids, the `external_test` split, its non-finite list,
  sequence clusters in every bootstrap on it, the comparisons with and without C4, the
  per-test and combined verdicts, the 28-model card with H2's arm read through the committed
  `check.json`.
- The image-reliance passes and the mask audit open the images one batch at a time (the same
  answers; tested), so PolypGen's images fit in memory.
- Checked by tests: one model asks for exactly 4N + 3P scored images on the synthetic set (the
  time formula); every interval of the scoring draws hashed sequence clusters (cluster labels
  are hashed like the ids: a single frame's label held its path); the comparisons on PolypGen
  stop if a compared model of the 28 lacks its outcomes and list the never-saved arms; the
  flips run without C4 on E0's matching probes.
- t per probe on a T4 (RC-S0b run 2, D05): 0.414 s for the 3B student, 0.584 s for the base
  teacher; not measured for the 2B or the quantized models.
- The summaries regenerate byte-identical on both pandas versions (the figure PDFs differ on
  this machine with or without the change; not committed).


## Iteration 122: 2026-12-14 (interactive)

- The amendment of 2026-12-14 (Soheil and Amir) recorded and pushed before its code: on
  PolypGen the image-reliance passes and the mask audit run on a frozen subset of at most 1,000
  images; the probe pass on every image.
- The cap's code, synthetic tests only: the stratified draw at freeze time, its digest and
  size in the committed record, the check in every scoring run, the reliance passes and the
  audit on the subset (the other-image pass pairs within it), `reliance_subset_images` in the
  results. Counted in a test: one model asks for N + 3S + 3P_S images.

## Iteration 123: 2026-12-15 (interactive)

- Round 1 of the amendment of 2026-12-13 committed unchanged (three zips, SHA-256 checked, no
  test number read): E2 seeds 1 and 2 with their calibration lists; the E5 activation B3 rerun's
  folder only (IDENTICAL; the 77 rows compared are every probe row of the committed file).
- The rerun's failed save: a 401 from Kaggle's dataset-status call after the login check had
  passed, escaping as a traceback with no `DATASET` line. `dataset_exists` reads that 401 as a
  403; `save_dataset.py` ends any failure with `DATASET ERROR`; the report quotes the last output
  line when there is none. The chain cell's summary greps `^- Outcome:` and `^- Saved as a
  dataset` and prints the disk used.
- The follow-up: F4, F5, F9, F6, F7 committed (own label folders; 48 shared files byte-identical
  to the committed blobs); F1 of notebook C recorded. F8's crash (`_group_size` on E6's None)
  fixed as the registered recovery does; tests for every arm's save and load-back and for E6's
  whole post-training path (they fail without the fix). Clarification of the scale-only retry
  rule (decision file section 14) before F8's rerun.
- Summaries regenerated: E2's rows now three-seed rows (main table's reference row included).

## Iteration 124: 2026-12-17 (interactive)

- Item 1 of the amendment of 2026-12-13 applied: after the futility stop the paper's tables,
  figures and macros read seed 0 of every arm; a separate 3-seed table filled by RC-C1. The
  eight tables and `numbers.tex` that round 1 had changed are identical to their earlier version
  (hash), on both pandas versions.
- `scripts/compare_outputs.py` (names, shapes, hashes; no value) and the rule in PROTOCOL.md.
- E4: the ImportError reproduced with a fresh install (tokenicer 0.1.14; the class is gone from
  0.0.31 on); `tokenicer==0.0.23` pinned and imported in a fresh environment; an import check
  before step 1 of every quantization card; the evaluation-only path; `training_steps.json`
  from now on; the cell that prints and rebuilds the skipped updates.
- RC-X2: the download script (one release, access and disk checks, MD5, counts only), the layout
  check against the loader, an images-only folder for the dHash count (it would have counted the
  masks), the cells of part A, the freeze and the vision scan. Tested on a synthetic release and a
  fake client; the real client only on public metadata, without an account.
- Records: the section-10 addendum, the owners and sharing, the simpler save cell.

## Iteration 125: 2026-12-17 (interactive)

- Round 2 and E4's training session committed unchanged (five zips, 63 files, SHA-256 checked, no test
  number read). E4's `train_loss_final` row without a finite value removed in its own commit.
- The failed saves of account 3 were share failures (an unknown user name); a share failure no longer
  reads as a failed save. Tests with a client that exits as the real one does.
- The benchmark flag per run; after the fix the main and ablation tables are byte-identical to their
  version before round 2, on both pandas versions.
- X3c checked against the client's source; X3d written for the other outcomes and run here on
  synthetic E7 and E9 runs with a stand-in client. RC-E9's card never exported outcomes: unless saved
  by hand, they are only in that notebook version's `outputs/`.
- PolypGen: the entity checked; the token from Kaggle Secrets only; the loader leaves out the release's
  two kinds of copies; the cell searches the release for the sequences' centres and compares the
  paper's Figure 7 with its totals; the freeze refuses images without a centre. The Synapse page
  forbids redistribution and names Kaggle, so the save step is gone.
- RC-E4: which tensors are fp16 in the backward pass, traced on CPU; the cell that saves the model.

## Iteration 126: 2026-12-17 (interactive)

- Amendment of 2026-12-18 (Soheil and Amir, recorded 2026-12-17), committed alone before any code:
  PolypGen's sequences take the authors' map if given, else count overall only (stratum `unknown`, left
  out of the analysis without C4); each sequence folder is its own cluster.
- The loader, the freeze and the comparisons follow it, with a test for each branch (map, no map, a map
  that does not fit) and a test that the analysis without C4 still writes only valid rows when it holds
  no negative image.
- RC-X2: on hold until the authors answer (no Kaggle download at all); the mail's date to fill in; the
  two options if they say no (section 3d), neither chosen.
- E7 B2 seed 1 flagged (research lead); the 3-seed table marks it. E4's row and the share fix accepted.
- RC-X2 section 6: Amir's part-A record committed as sent, with the research lead's three notes (access
  unconfirmed, 3,419,253,506 bytes against the disk rule, the centre table is the paper's). X3d's owners
  and notebooks for E7 and E9 recorded.
- F8 (E6) committed: its label folder and rebuild check; the zip's 29 other files byte-identical to the
  committed ones. F4-F9 all done.

## Iteration 127: 2026-12-18
- Stage / item: records of the follow-up; the amendment's readings; the comparison step's "not
  estimable"; E9's outcome format; the follow-up's analysis (card RC-FU1).
- Did: notebook A's summary and E7U's rebuild check committed unchanged (`cf7292b`); the readings
  of the amendment of 2026-12-18 confirmed into the entry, pushed alone (`e690766`); the
  specifications before any code (`a14d99d`: card RC-FU1, the non-finite note's addendum, RC-EX1
  section 2b with every arm's outcome arrays, the 15.3 pointer); then `compare_stage.not_estimable`
  (`choices.json` names what a subset cannot estimate, no row written), RC-EX1's "not checked"
  label, `scripts/fbr_followup_analysis.py` with `evaluation/fbr_followup_analysis.py`, tests
  (`test_fbr_followup_analysis.py`; E9's 14 arrays in `test_compared_arms.py`; the not-checked arm
  in `test_exploratory.py`; "not estimable" in `test_polypgen_external.py`), X3d's E9 row, RC-X2S,
  decisions log, status.
- Verified: ruff check, ruff format --check; pytest torch 1,710 passed / 10 failed / 8 skipped,
  pandas 2.3.3 1,471 / 6 / 30, GPTQ subset 43 / 2 / 3 (the failures: the known Windows-only ones,
  the same names as before). No test value read; RC-FU1 not run on the committed files.
- Commit: this iteration's last commit.
- Next: RC-FU1's cell when the research lead says so; X3d E7 then E9 (Amir).
- Needs the team: the research lead: whether to add paired intervals (the follow-up's hand-offs)
  to RC-FU1; the few-negatives case of the comparison step's intervals.

## Iteration 128: 2026-12-19
- Stage / item: S08, E4 evaluated; undefined bootstrap draws; RC-FU1's paired intervals.
- Did: E4's evaluation committed unchanged (`d747dac`), its dataset recorded, PS3 moved to account
  3; Amir's E7 B2 test and E9 outcome datasets recorded as made (check lines pending). The
  amendment of 2026-12-18 on undefined bootstrap draws committed alone (`9fe2bf5`), then coded for
  every interval (`statistics.interval_from_draws`; `*_intervals.json` beside each rows file and
  `comparison.csv`). RC-FU1's paired intervals specified (`cbceffa`), then coded
  (`evaluation/fbr_followup_intervals.py`, `--outcomes`). Tests: `test_statistics.py`,
  `test_evaluation_runner.py`, `test_compare_stage.py`, `test_comparisons.py`, `test_exploratory.py`,
  `test_fbr_followup_intervals.py` (new), `test_fbr_followup_analysis.py`. Summaries rebuilt
  with E4's rows. RC-C1, RC-X2S and RC-FU1 cards, decisions log, status.
- Verified: ruff check, ruff format --check; pytest torch 1,727 passed / 10 failed / 8 skipped,
  pandas 2.3.3 1,488 / 6 / 30, GPTQ subset 43 / 2 / 3 (the failures: the known Windows-only ones,
  the same names and reasons as iteration 127). The aggregator's outputs are byte-identical with
  and without the code change (both runs compared by `cmp`); they differ from HEAD only by E4's
  rows. Label-count check (names only): no committed per-arm interval expected above 0.01%
  undefined draws. No test value read.
- Commit: this iteration's last commit.
- Next: RC-FU1's cell when the research lead says so; PS3 (account 3).
- Needs the team: the research lead: readings (a)-(f) of the amendment on undefined draws; that
  RC-FU1's audit draws follow the card (audit probes with their image), not RC-C1's separate audit
  bootstrap.

## Iteration 129: 2026-12-19
- Stage / item: S08, readings of the amendment on undefined draws; RC-FU1 changes.
- Did: readings (a)-(f) recorded as confirmed, (c) with reduced draws and (f) extended to the
  p-values (`9337072`, pushed alone). RC-FU1's card changed first (`45bbbe9`). Code: reduced
  draws beside every macro interval (per-arm rows, comparisons with a macro headline, RC-FU1's
  `reduced_draws` column); the rule on bootstrap p-values (`p_value_from_draws`; a not-estimable
  `p:` or `p_holm:` writes no row, its reason beside the rows; Holm keeps the family's size);
  RC-FU1's audit in its own bootstrap as RC-C1's, a per-split stop on different probes with exit
  5 at the end. Tests in `test_statistics.py`, `test_compare_stage.py`, `test_comparisons.py`,
  `test_evaluation_runner.py`, `test_fbr_followup_intervals.py`. RC-C1 card, decisions log,
  status.
- Verified: ruff check, ruff format --check; pytest torch 1,733 passed / 10 failed / 8 skipped,
  pandas 2.3.3 1,494 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same
  names and reasons as iteration 128). The aggregator's outputs are byte-identical to HEAD's
  (`compare_outputs.py`). No test value read.
- Commit: this iteration's last commit.
- Next: RC-FU1's cell once every `fbrf-*` dataset is shared with Soheil; the X3d and X3c lines.
- Needs the team: the research lead: Holm with a not-estimable p-value (entered as 1; its own
  `p_holm:` not estimable; H3 then pending).

## Iteration 130: 2026-12-20
- Stage / item: S11, PolypGen permission; cells for Amir; Holm and the verdict label.
- Did: Soheil's permission record committed alone in RC-X2 section 6 (one clause reworded at his
  request), the hold lifted in RC-X2 and RC-X2S, section 3d marked not used (`6374646`, pushed
  alone). Then: the sharing guard in `save_dataset.py` / `kaggle_dataset.py`; the three cells
  (download saves `polypgen-raw`, freeze shares with Soheil only, scan saves nothing but the hashed
  list); the freeze's counts without C4; RC-X2S section 2a (accounts, inputs, GPUs, chaining,
  sharing gaps); the "not estimable" verdict label. Tests: `test_kaggle_dataset.py`,
  `test_polypgen_cells.py` (new), `test_polypgen_external.py`, `test_figures_verdicts.py`.
- Verified: ruff check, ruff format --check; pytest torch 1,744 passed / 10 failed / 8 skipped,
  pandas 2.3.3 1,505 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same
  names and reasons as iteration 129). The aggregator's 25 outputs are byte-identical to HEAD's
  (`compare_outputs.py`), `VERDICTS.md` included. No test value read.
- Commit: this iteration's last commit.
- Next: Amir's download cell; the freeze; the stop at the small-polyp count.
- Needs the team: the research lead: whether PolypGen outcomes stay authors-only (coded so).

## Iteration 131: 2026-12-20
- Stage / item: S11, PolypGen download: the archive holds one inner archive.
- Did: recorded Amir's first download lines as a run note in RC-X2 section 6 (exit 5, nothing
  saved). `extract()` now extracts exactly one inner zip where it lies, with the outer archive's
  checks (system files left out, no encryption, the disk rule, no path leaving the folder, the
  file count; new: the explicit path check and a readable compression method), then deletes it;
  the inner archive is printed from the outer listing before any extraction; a third level, two
  inner archives or an inner non-zip stop; the
  outer archive's other files are kept and counted apart; `release.json` records the inner
  archive's name, size, CRC-32 and file count. The cell's code is unchanged (its expected lines and
  time updated). Tests: `test_polypgen_download.py` (one inner zip with a README in two layouts;
  five stops).
- Verified: ruff check, ruff format --check; pytest torch 1,751 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,512 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures,
  the same names and reasons as iteration 130). No test value read.
- Commit: this iteration's last commit.
- Next: Amir's rerun of the download cell; the freeze; the stop at the small-polyp count.
- Needs the team: nothing new.

## Iteration 132: 2026-12-20
- Stage / item: S11, PolypGen's second download: the layout stop.
- Did: the run note and the research lead's decisions in RC-X2 section 6, the reading of the
  centres under the amendment of 2026-12-18 (`docs/preregistration.md`) and the reading of the
  freeze on images without a mask (`docs/decisions/polypgen_part_b_2026-12-13.md`), pushed alone.
  Then `data/polypgen.py` and `scripts/polypgen.py`: the concatenated copies (a check in `layout`
  by name and size, then second copies), images without an exactly matching mask excluded and
  counted with their hashed ids in the record and a stop above 0.5 %, a stop on two images matched
  to one mask, second copies out of the mask count, the files in mask folders counted by
  `describe`, the centres the release's own files give (`release_centres`, branch
  `release-internal`). Tests: `test_polypgen_release.py` (new); `test_polypgen_download.py`,
  `test_polypgen.py`, `test_polypgen_external.py` updated.
- Verified: ruff check, ruff format --check; pytest torch 1,764 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,525 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures,
  the same names and reasons as iteration 131). The aggregator's outputs are byte-identical to
  HEAD's (`compare_outputs.py`). No test value read.
- Then (review): counts of the naming for a concatenated copy without its original (never a
  match); the freeze waits for the research lead's answer on choices (c) and (d) (RC-X2 3c); the
  folder rows of `describe` checked through the aggregator (macro names accepted and unique).
- Commit: this iteration's last commit.
- Next: Amir's rerun of the download cell; the research lead's answer on (c) and (d); then the
  freeze and the stop at the small-polyp count.
- Needs the team: the research lead: the code's choices (a) to (g) in the decisions log.

## Iteration 133: 2026-12-20
- Stage / item: S11, the research lead's readings (c) and (d) on the release's centres.
- Did: recorded the readings under the amendment of 2026-12-18 and in the decisions log (choices
  (a), (b), (e), (f), (g) accepted); `centre_tokens` and `sequence_tokens` (exact tokens set off by
  `_`, `-`, `.`, `/` or a name's ends; centres uppercase only) used by every source; the freeze's
  wait lifted in RC-X2 3c. Test: `test_a_centre_is_read_only_from_an_exact_uppercase_token`.
- Verified: ruff check, ruff format --check; pytest torch 1,765 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,526 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures,
  the same names and reasons as iteration 132). No test value read.
- Commit: this iteration's last commit.
- Next: Amir's rerun of the download cell; the freeze; the stop at the small-polyp count.
- Needs the team: nothing new.

## Iteration 134: 2026-12-23
- Stage / item: S11, PolypGen: the preparation recorded, the scoring prepared (RC-X2, RC-X2S).
- Did: committed the external drop list unchanged and made `apply_drop` report a missing external id as a
  count only; recorded the runs (3) to (6), the deviations and the facts for the paper (RC-X2 section 6,
  `docs/data_cards/polypgen.md`), with the describe, overlap and release reports; summaries rebuilt (164
  count rows added, none changed). Then `scoring-checks` (stops on an empty split, a missing size or a
  split other than the pinned one), `check_sharing.py`, and the session page with 28 models in ten sessions,
  none on account 3. Two of the 18 sharing gaps are closed by the records. Formatted three files of
  `038b210` (CI was red since then).
- Verified: ruff check, ruff format --check; pytest torch 1,779 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,540 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same names as iteration
  133). CI green on `c7fb4d5`. No test value read.
- Not tested here: the restore, the real shared data and the real sharing (Kaggle only).
- Commit: this iteration's last commit.
- Next: the go; the packed cell, its restore as tested code; the sharing checks; then session S1 alone.
- Needs the team: the go and its date; the two questions to the research lead (decisions log).

## Iteration 135: 2026-12-23
- Stage / item: S11, PolypGen: the go, the research lead's answers (RC-X2, RC-X2S).
- Did: recorded the go of 2026-12-22 by Soheil and Amir; the reading on frozen images near our training
  images in dHash alone (`docs/decisions/polypgen_part_b_2026-12-13.md`): `scoring-checks` reports the
  count with its share and no longer stops on it; the note on `038b210`'s preview receipt
  (`docs/preregistration.md` section 10, under the amendment of 2026-12-18 on the centres), each of its
  conditions checked against the code; C5's removals reworded. RC-X2S is blocked only on the packed cell.
- Verified: ruff check, ruff format --check; pytest torch 1,779 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,540 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same names as iteration
  134). CI green on `822ea2a`. No test value read.
- Commit: this iteration's last commit.
- Next: Amir's packed cell: check it, add it to RC-X2, make its restore a tested script; then session S1.
- Needs the team: the packed cell; account 3's seven model datasets shared with `stamir`.

## Iteration 136: 2026-12-23
- Stage / item: S11, PolypGen: Amir's packed cell and the restore for the scoring (RC-X2, RC-X2S).
- Did: recorded the cell unchanged in RC-X2 section 6 (its three reports are byte-identical to the committed
  ones); `scripts/polypgen.py restore` with the cell's checks, the previews and total size against the
  committed release record, and one digest over all 26,920 files (S1 records it, later sessions stop on
  another); the restore first in every session of the page; RC-X2S `ready`.
- Verified: ruff check, ruff format --check; pytest torch 1,790 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,551 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same names as iteration
  135). `run_card.py --dry-run` accepts S1's model. CI green on `3b7b2b4`. No test value read.
- Not tested here: the real pack, its restore time and disk use (S1 prints them).
- Commit: this iteration's last commit.
- Next: S1 on Soheil's account; commit its digest and record it in RC-X2S; correct the times; then S2.
- Needs the team: S1; account 3's seven model datasets shared with `stamir`.

## Iteration 137: 2026-12-23
- Stage / item: S11, PolypGen: S1 recorded, the other nine sessions ready; PS3's stopped save (RC-X2S, RC-EX1).
- Did: S1's files and the release digest committed unchanged (`7ad0053`, SHA-256 checked); the digest and the
  counts after the drop in RC-X2S section 6; the session page's `EST` values and totals from S1's measured
  times; the summaries rebuilt with S1's 91 external rows (no existing row changed); cell PS3-save (completion
  page), which compares PS3's two files with the dataset that refused them.
- Verified: ruff check, ruff format --check; the scoring cells differ from S1's in `EST` only, and `src/` and
  `scripts/` are unchanged since S1's commit; pytest torch 1,797 passed / 10 failed / 8 skipped, pandas 2.3.3
  1,558 / 6 / 30, GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same names as iteration
  136). No test value read.
- Not tested here: PS3-save's two downloads (its logic ran with a stand-in client).
- Commit: this iteration's last commit.
- Next: commit each session's files unchanged as they come, and rebuild the summaries.
- Needs the team: S2 to S5 and A1 to A5; account 3's seven model datasets shared with `stamir` (before A2 to
  A5); PS3-save on account 3; whether the sessions' `environment.json` is committed.

## Iteration 138: 2026-12-24
- Stage / item: S11, PolypGen: twelve more models scored (RC-X2S, Soheil's S2 to S5 in two notebooks).
- Did: the twelve models' files committed unchanged (`7becc16`, SHA-256 checked, 1,060 rows); the summaries
  rebuilt (`ae775e2`; no row of `all_rows.csv` changed, and in `by_arm.csv` only E2's external rows, now over two
  seeds); hashes, row counts and times in RC-X2S section 6; `E1-s0`, which the cell did not find attached, gets
  session S4b.
- Verified: ruff check, ruff format --check; every session at `65c4480` with S1's release digest; pytest torch
  1,797 passed / 10 failed / 8 skipped, pandas 2.3.3 1,558 / 6 / 30, GPTQ subset 43 / 2 / 3 on `028a8b5` (the known
  Windows-only failures, the same names as iteration 137). No test value read.
- Commit: this iteration's last commit.
- Next: commit S4b's and Amir's files as they come, and rebuild the summaries; after the 28th, the comparisons.
- Needs the team: S4b; A1 to A5; account 3's seven model datasets shared with `stamir` (before A2 to A5); PS3-save
  on account 3; whether the sessions' `environment.json` is committed.

## Iteration 139: 2026-12-25
- Stage / item: S11, PolypGen: `E1-s0`'s top-up, the environment files, two checks on the committed rows (RC-X2S).
- Did: E1 seed 0's files committed unchanged (91 rows) and the summaries rebuilt (no existing row changed); 14
  environment files; the E1 adapter's address corrected on seven pages and in two scripts' help texts; S4b removed.
- Checked by names and presence only: every primary row with its interval in all 14 files; the short files lack
  reliability bins only. The committed macros of E2, E7 and E5 magnitude on PolypGen equal seed 0's rows.
- Tests added: the page's dataset names against the input paths in the committed run reports; the external rows of
  seeds 1 and 2 change nothing the paper reads.
- Found, not changed: `external.tex` (T6) reads metrics named `external:*`, which no code writes; every cell is `--`.
- Verified: ruff check, ruff format --check; pytest torch 1,799 passed / 10 failed / 8 skipped, pandas 2.3.3 1,560 /
  6 / 30, GPTQ subset 43 / 2 / 3 on `40abe92` (the known Windows-only failures, the same names as iteration 138); each
  new test fails when the seed filter or the address is broken. No test value read.
- Commit: this iteration's last commit.
- Next: commit Amir's files as they come, and rebuild the summaries; after the 28th, the comparisons.
- Needs the team: A1 to A5; PS3-save on account 3; the research lead's word on T6.

## Iteration 140: 2026-12-25
- Stage / item: S11: Amir's 14 PolypGen models (28 of 28), T6, the PolypGen breakdowns, RC-C1's inputs and the CPU
  analyses' notebooks.
- Did: Amir's files committed unchanged (`9e9ca9f`, 1,247 rows) with the environment files (`ab95236`), and the summaries
  rebuilt (no existing row changed); all 28 models checked by name and presence. T6 reads the main table's four metrics at
  seed 0; two appendix tables for the breakdowns; `scripts/analysis_inputs.py`; two notebooks
  (`docs/runs/SESSIONS_2026-12-25_analyses.md`); RC-C1 `ready`, with its list of missing inputs brought up to date.
- Tests added: T6 has a value for every scored arm; the two appendix tables; the input selection and the page's cells.
- Blinding: while checking the layout of `external.tex` a masked view hid every digit but showed the minus sign of one
  lesion-mask cell. No choice followed from it: T6's rows and metrics were already fixed. Masks hide signs from now on.
- Verified: ruff check, ruff format --check; pytest torch 1,821 passed / 10 failed / 8 skipped, pandas 2.3.3 1,582 / 6 / 30,
  GPTQ subset 43 / 2 / 3 (the known Windows-only failures, the same names as iteration 139). On made-up outcomes of the
  real sizes, notebook B's cell ran to the end, and in notebook A RC-C1 and RC-EX1 did; RC-FU1 stopped there, as it must
  on outcomes that do not reproduce the committed rows. No test value read but for the sign above.
- Commit: this iteration's last commit.
- Next: commit the PolypGen comparisons and the internal analyses unchanged as they come; rebuild the summaries.
- Needs the team: X3d for E5 magnitude and activation (Soheil), E5 Taylor and E6 (account 3); the sharing check; notebook
  B; X3c for E5R and E7U; PS3-save; the research lead's word on values per centre.

## Iteration 141: 2026-12-25
- Stage / item: S11: metrics per centre on PolypGen (exploratory), RC-C1's last inputs, the sharing check.
- Did: the dated note first, on its own and pushed before any code (`beb6bb6` holds its decisions-log entry only, `f33d975`
  its text: the file's name was given in capitals and git passed it over); then `scripts/polypgen_centres.py`, a step of
  RC-X2S's comparison session after the registered comparisons and their tables, and two appendix tables (seed 0; seeds 1
  and 2 apart). The three X3d recoveries, PS3 and the research lead's answers recorded; both notebooks' attach lists by
  owner; notebook A stops before anything if an input is missing. `check_sharing.py` lists another account's files instead
  of asking for the dataset's status, and a `GAP` line gives Kaggle's answer.
- Tests added: every group's values, intervals and undefined draws equal the evaluation's own functions on the group's
  rows; the "not estimable" cases (no negatives, no positives, no small positives, no subset positives, too few negatives
  for an interval); the stops; the tables; the sharing check with the status refused and the listing given.
- Verified: on `791879d` (only these pages changed after it), passed / failed / skipped: torch 1,841 / 10 / 8, pandas
  2.3.3 1,602 / 6 / 30, GPTQ 43 / 2 / 3; every failure is a known Windows-only one. Both notebook cells ran on made-up
  outcomes (page of 2026-12-25, section 5); notebook A's at `527e65d`, whose path the later commit does not touch. The
  paper was not compiled (no LaTeX here). No test value was read.
- Commit: this iteration's last commit.
- Next: commit notebook B's results unchanged when they come, and rebuild the summaries.
- Needs the team: Soheil: the sharing check again, notebook B; Amir: X3c for E7U (`stamir/mip-code9/1`) and E5R (the
  version still to be named); then notebook A.

## Iteration 142: 2026-12-25
- Stage / item: S11: RC-X2S's comparison session (notebook B).
- Did: its three folders committed unchanged (`7df695e`: 156 files, each equal to the zip's byte for byte), the summaries
  and tables rebuilt (`798f48f`; equal in content to the session's own). Hashes, file lists and checks: RC-X2S section 6.
- Verified: on `798f48f` (only pages changed after it), passed / failed / skipped: torch 1,841 / 10 / 8, pandas 2.3.3
  1,602 / 6 / 30, GPTQ 43 / 2 / 3; every failure is a known Windows-only one. Files were checked by names, statuses, counts
  and hashes; no test value was read.
- Commit: this iteration's last commit.
- Next: notebook A's results when they come, then the summaries once more.
- Needs the team: Amir: X3c for E7U and E5R; Soheil: the sharing check, then notebook A once.

## Iteration 143: 2026-12-27
- Stage / item: S11: records only.
- Did: `alexbd79/ex1-passes-acc3-b2b` (PC2) was never saved: both saves failed without Secrets, and it is being recovered
  from `alexbd79/notebook0c08deaf28/6`. The "re-saved on CPU" records are corrected, each with this date; notebook A's page
  names the dataset as missing. RC-FU1's table no longer names it: PC2 made no validation file.
- Blinding: on 2026-12-27 the research lead saw one parse-failure count in the output of PC2's notebook (E6 at B2,
  unfiltered test). No decision used it; the value is not recorded.
- Not checked: PC1's re-save (`alexbd79/ex1-passes-acc3-b2a`), recorded the same way; the sharing check lists its files.
- Verified: on `f92bdfb` (only this log and the status page changed after it), passed / failed / skipped: torch 1,841 /
  10 / 8, pandas 2.3.3 1,602 / 6 / 30, GPTQ 43 / 2 / 3; every failure is a known Windows-only one. Pages only: no code and
  no notebook cell changed.
- Commit: this iteration's last commit.
- Next: notebook A's results when they come, then the summaries once more.
- Needs the team: account 3: `ex1-passes-acc3-b2b`; Amir: X3c for E7U and E5R; Soheil: the sharing check, then notebook A.

## Iteration 144: 2026-12-27
- Stage / item: S11: RC-C1, RC-FU1 and RC-EX1 (notebooks A1 and A2); the completeness check before the freeze.
- Did: the results committed unchanged (`b27fe63`: 256 files, with the run reports of RC-C1 and of the PolypGen comparison
  session); the summaries, tables, `numbers.tex` and `VERDICTS.md` rebuilt (`06d2d83`; equal in content to RC-C1's own
  session); RC-C1's eight figures (`3cfa86e`), as its card's section 4 asks. The committed figures dated from 2026-11-16: four
  were empty placeholders and four held the first runs only, so that commit's text ("placeholders") is not exact. The cards'
  run reports are filled.
- Completeness check: passed but for one line: **H1 is `pending`** on both tests (RC-C1 section 6; decisions log). So no tag
  was set, and the verdict code is unchanged until the authors decide.
- Empty cells in the paper's tables: `efficiency.tex` (all 15 arms, 105 cells) and the peak memory of `appendix_e9.tex` (E0, E9,
  E2, E3 `w4`) wait for RC-T1's timing GPU; `appendix_updates.tex`, E1 seeds 0 to 2 (updates skipped by the scaler, non-finite
  losses: 6 cells): E1 was trained before these counts were recorded (decisions log, the entry on E1's three seeds). The
  captions do not state these reasons yet, apart from "on the timing GPU".
- Blinding: a command that should have listed file names printed the text of two old figures drawn from test rows (decisions
  log, 2026-12-27). No decision used it.
- Verified: on `3cfa86e` (only pages changed after it), passed / failed / skipped: torch 1,841 / 10 / 8, pandas 2.3.3 1,602 /
  6 / 30, GPTQ 43 / 2 / 3; every failure is a known Windows-only one. The tests that read the pages were run again after the
  edits: no new failure. ruff check and ruff format --check are clean. The paper was not compiled (no LaTeX here).
- Commit: this iteration's last commit.
- Next: H1 as the authors decide; the completeness check again; the tag; RC-T1.
- Needs the team: the decision on H1; A2's `commit:` line; after the freeze, the decision to end the research lead's blinding.

## Iteration 145: 2026-12-27
- Stage / item: S11: H1's label after the futility stop; the completeness check again; the analysis freeze.
- Did: the dated note first, alone and pushed before the code (`dc1e65c`); then `verdict_h1`'s branch and `VERDICTS.md`
  (`d8dc25f`; no other output changed); the follow-up study's place in the paper (appendix, with a short paragraph in the main
  text) and the reason for E1's empty cells in the caption (`07e2673`).
- Tests: five added (the branch, one row absent, one not estimable, confirmatory rows first, the comparator of the
  committed choice; `_3seed` rows are in the first two). Two tests of `test_compare_stage.py` asserted the old label
  (`pending` after a futility stop) and now assert `exploratory` with the two rows only.
- Completeness check, the seven points: (1) rebuilt, nothing changes; (2) RC-C1's criteria met; (3) no verdict `pending`; (4) the
  combined column equals `combine_tests` for H1 to H4; (5) the main table and H1 to H4 read seed 0 only; (6) every empty cell
  has a recorded reason (iteration 144, corrected in the decisions log: 23 cells of `efficiency.tex` do not wait for RC-T1's
  numbers); (7) the suites below, and CI before the tag.
- Verified: on `07e2673` (only pages changed after it), passed / failed / skipped: torch 1,846 / 10 / 8, pandas 2.3.3 1,607 /
  6 / 30, GPTQ 43 / 2 / 3; every failure is a known Windows-only one. ruff check and ruff format --check are clean. The paper
  was not compiled (no LaTeX here). No test value was read.
- Commit: this iteration's last commit, which the tag names.
- Next: RC-T1 once the GPU and the precision are chosen; the results section after the blinding has ended.
- Needs the team: the end of the research lead's blinding; RC-T1's choices; A2's `commit:` line.

## Iteration 146: 2026-12-27
- Stage / item: S11: the end of the research lead's blinding; RC-T1 decided and prepared; the values for the results section.
- Did: two dated entries first, RC-T1's decision (`94dc6c3`) before the end of the blinding (`2d5d9a3`), because it was made
  before. Then RC-T1 (`f69424a`): `hardware.final_timing` and `hardware.precision`; T5 without the file size and with "n/a" by
  the kind of the model, not by a missing row; the caption; `scripts/final_timing.py` (sizes, check, download, run, verify,
  pack) and the guide. Then `docs/results/SEED0_VALUES.md`, copied from committed rows by `scripts/seed0_values.py` (`faf394f`).
- Safeguards: stage 07 refuses the final timing unless the only GPU is the decided one; a dry run writes
  `efficiency_dry_run.csv`, which no table reads; results are written outside the clone, so the committed development files
  and their `environment.json` are not touched; the GPU must be idle before and after each model; the Kaggle login is read from
  the environment only and is not passed to the timed processes; a dataset that lists a PolypGen file stops the download.
- Not tested here: anything on a real GPU, the download through Kaggle's API, the 7B on one card. RC-T1 section 3 tries the
  first two for free. The rental pages were read, the console was not opened.
- Found: the operating-point lesion-mask effect is committed for the validation and the two internal tests, not for PolypGen;
  no interval of a sensitivity is committed. Neither was computed.
- Verified: the suites ran on `2bfe624` and found one new failure in torch and in pandas 2.3.3, a missing docstring. It is
  fixed (`f32bd10`), and the four test files it touches pass in both (494 each). Counts with that test counted as passed,
  passed / failed / skipped: torch 1,871 / 10 / 8, pandas 2.3.3 1,632 / 6 / 30, GPTQ 43 / 2 / 3; every remaining failure is a
  known Windows-only one. ruff check and ruff format --check are clean. The paper was not compiled (no LaTeX here).
- Commit: this iteration's last commit.
- Next: the dry run's zip; then the rented run and T5; the results section.
- Needs the team: Soheil's dry run and the rental; A2's `commit:` line.

## Iteration 147: 2026-12-27
- Stage / item: after the results: the three post hoc additions A, B and C (pre-registration section 10, amendment of 2026-12-27).
- Did: the amendment alone and first (`55d95be`). Then the models and sessions (`8ab16d2`), the analyses (`f37628d`), and the session
  page with one cell per account (`55e906b`).
- Safeguards: the futility guard stays, and lets exactly E3 `w8` and `w4` at seeds 1 and 2 through, only once `confirmed` in
  `configs/preregistration/amendment_2026-12-27.yaml` is filled. The quantization stops unless the settings and the calibration images are
  those in seed 0's saved manifest. A follow-up model must reproduce its saved validation margins before it sees PolypGen. No model is
  scored twice. `scripts/check_session.py` stops a notebook before any GPU work if the login, a dataset, the sharing names or a GPU is missing.
- Apart from the frozen outputs: the 12 models are a list of their own; rows, outcomes and tables have their own places. A test runs
  stage 08 on the committed results with and without the new files and compares every summary, table, macro file and the verdicts byte for byte.
- Not tested here: anything on a real GPU or on Kaggle; the time of the reload check on Kaggle is an estimate.
- Found: `soheiljafarifard/e2-seed1-adapter` was saved without being shared, and account 3 needs it for part B.
- Verified: the suites ran on `55e906b`, passed / failed / skipped: torch 1,948 / 10 / 8, pandas 2.3.3 1,704 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. Afterwards table C got E2's registered recall beside its value, and two captions name the
  interval; the test files this touches pass in torch and in pandas 2.3.3 (410 each). ruff check and ruff format --check are clean.
  The paper was not compiled (no LaTeX here).
- Commit: this iteration's last commit.
- Next: P1, P2 and C1; after the confirmation Q, then P3 and C2.
- Needs the team: Soheil's confirmation (and whether Amir agrees); the research lead's word on the nine readings.

## Iteration 148: 2026-12-27
- Stage / item: after the results: the confirmations for the amendment of 2026-12-27.
- Did: recorded below the amendment and in the decisions log that Soheil and Amir confirm the exception to item 5 of the amendment of
  2026-12-13 (exactly E3 `w8` and `w4` at seeds 1 and 2) and that the research lead confirms readings 1 to 9; filled in `confirmed`.
  The amendment's own text is unchanged. The run pages say that Q can start.
- Recorded as told: `soheiljafarifard/e2-seed1-adapter` is shared with `alexbd79` (Soheil); Q's first check tests it.
- Verified: the suites ran on `ffba562`, passed / failed / skipped: torch 1,948 / 10 / 8, pandas 2.3.3 1,704 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean. The plans of the four runs build; other seeds and
  variants after the stop are still refused.
- Commit: this iteration's last commit.
- Next: Q, P1, P2 and C1; then P3; then C2.
- Needs the team: the runs.

## Iteration 149: 2026-12-27
- Stage / item: the post hoc addition C, the new paper, the author lists (research lead's prompt 2026-12-27e).
- Did: (1) `6871eb1`: C1's two files, byte for byte, and the decisions-log entry. (2) `24671c6`: the first draft moved unchanged to
  `paper/old/`; the TMLR version unpacked into `paper/tmlr/` (32 files, each equal to the archive's); `tests/test_paper.py` and
  `tests/test_polypgen_centres.py` read the first draft in its new place. (3) `12ef0a2`: the author lists.
- Checked: the paper's scripts, run on the committed results, give `values.tex` and the nine tables byte for byte (on Windows after
  writing LF line ends; as run there, they differ in CR only). The eight figures have the same drawing commands, characters and page
  size; their font differs (Arial here, Inter in the archive), and with it the places of labels and legends. The archive's figures are
  committed. Every macro, citation, label, input and figure of the paper resolves; no LaTeX here, so it was not compiled.
- Not covered by a test: the check against hand-typed numbers reads the first draft only.
- No earlier results file, table or figure changed; the tag `analysis-freeze-2026-12-27` is where it was.
- Verified: the suites ran on `12ef0a2`, passed / failed / skipped: torch 1,948 / 10 / 8, pandas 2.3.3 1,704 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: the results of Q, P1 and P2; then P3; then C2.
- Needs the team: the runs; the points about the paper reported to the research lead.

## Iteration 150: 2026-12-29
- Stage / item: the results of Q, P1 and P2, the newer paper, old paths, owners (research lead's prompt 2026-12-29f).
- Did: (1) `0e5f1ea`: the rows and run reports of 12 models, byte for byte: 358 rows per quantized seed (validation 114, both internal
  tests 119 each, quantization 6), 91 per follow-up model. RC-PH1's eight reports carry the model in their name. (2) `87c70d0`:
  `paper/tmlr/` replaced whole (33 files, each equal to the archive's). (3) `bb4e878`: old paper paths corrected, `make paper` and
  `.gitignore` included; three tests hold the typed counts and weights of the text against the committed files. (4) `d8f6689`: present
  owners, by `docs/team.md`, on the pages that describe the present.
- Checked, rows: every pass line of sections 3 and 4 of the session page; row counts against the summaries; one experiment, budget and
  seed per file; no metric twice, no empty or non-finite value; each value inside its interval; 10,000 draws, none undefined; the same
  image and polyp counts as the committed rows of the sibling models; no file name or image id. No analysis was run on them.
- Checked, paper: its scripts give `values.tex` and the nine tables byte for byte (on Windows after writing LF line ends; as run there, CR
  only). Figure 1's numbers pass the script's check; its file is kept (no `node`, no `rsvg-convert` here). The other seven figures differ in
  font only. Not compiled (no LaTeX here).
- No earlier results file, table or figure changed; the tag `analysis-freeze-2026-12-27` is where it was.
- Verified: the suites ran on `d8f6689`, passed / failed / skipped: torch 1,951 / 10 / 8, pandas 2.3.3 1,707 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: P3; then C2.
- Needs the team: P3's run; the points about the paper reported to the research lead.

## Iteration 151: 2026-12-30
- Stage / item: the rows of notebook P3 (research lead's prompt 2026-12-30g, step 1).
- Did: `585ed20`: E3 `w8` and `w4` at seeds 1 and 2 on PolypGen, 91 rows, the interval file and the run report per model, byte for byte.
  RC-PH1 is `done`: 12 of 12 models.
- Checked: every pass line of section 4 of the session page; one experiment and seed per file; no metric twice, no empty or non-finite
  value; each value inside its interval; 10,000 draws, none undefined; the same image and polyp counts as the committed rows of seed 0 and
  of E2 at the same seed; each model's threshold equals the one of its own committed validation rows; no file name or image id. No analysis
  was run on them.
- Not started: steps 2 and 3 of the prompt. They need the agreement of both authors, which did not come with it.
- No earlier results file, table or figure changed; the tag `analysis-freeze-2026-12-27` is where it was.
- Verified: the suites ran on `585ed20`, passed / failed / skipped: torch 1,951 / 10 / 8, pandas 2.3.3 1,707 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: C2.
- Needs the team: both authors' answer on steps 2 and 3, best before C2 runs.

## Iteration 152: 2026-12-30
- Stage / item: analysis D, and the correction about account 3 (research lead's prompts 2026-12-30g, steps 2 and 3, and 2026-12-30h; Soheil
  and Amir agree to D, and Soheil makes the statement on account 3).
- Did: (1) `9094b19`, pushed alone before any code: the amendment of 2026-12-30. (2) `bfc33aa`: the part `refit`
  (`post_hoc_refit.py`), its table, 22 tests, and block C2's last line `analyses recipe seeds refit` with `stamir/polypgen-external-set` (43
  datasets). (3) `5db85bc`: the correction in the decisions log, two dated notes, and the pages on the present. (4) `30d40e8`: one date cited in the amendment corrected by a note below it (the rule on
  thresholds stands in the confirmation of 2026-12-07), and one more test. (5) `2c85509`: docstrings that the project's test asks for.
- Two folders `seqN` and `seqN_neg` go into one half, as the prompt asks. RC-X2 records them as different videos (2026-12-20), which the
  agent had overlooked when it raised the point; the entry says so and leaves it to the research lead.
- Checked, D: 13 deliberate mistakes in the module are each caught by a test; every threshold and measure equals a count by hand on scores
  with ties; analysis C's committed table comes out byte for byte the same. On made-up outcomes of PolypGen's size the part takes 5 s.
- Not run on real outcomes. On Kaggle the part stops before it writes if a model does not equal its committed rows or C(ii)'s recall.
- No earlier results file, table or figure changed; the tag `analysis-freeze-2026-12-27` is where it was.
- Verified: the suites ran on `2c85509`, passed / failed / skipped: torch 1,976 / 10 / 8, pandas 2.3.3 1,732 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: C2.
- Needs the team: the research lead's answer on D's eight readings; then Soheil's run of C2.

## Iteration 153: 2026-12-31
- Stage / item: the output of notebook C2 (research lead's prompt 2026-12-30i).
- Did: (1) `98f7e11`: the research lead's confirmation of D's eight readings, written after the run, which the entry says. (2) This commit: the
  output of C2, unchanged (`recipe`, `seeds`, `refit`: a `.csv` and a `.tex` each), and C2 marked as done.
- Checked: every pass line of the session page; the zip's 54 files that were already committed are byte-identical. The committed code writes the
  same four tables from the zip's rows, byte for byte. Every model value of `recipe` and `seeds` equals its committed row, and every
  difference, mean and SD its parts; the readings, smallest n and counts of arms of `refit` follow from its own medians and shares.
- Not checked here: the splits and intervals themselves, which need the outcomes files.
- No earlier results file, table or figure changed; the tag `analysis-freeze-2026-12-27` is where it was; `paper/tmlr/` is not touched.
- Verified: the suites ran on this commit's content, passed / failed / skipped: torch 1,976 / 10 / 8, pandas 2.3.3 1,732 / 6 / 31, GPTQ 43 / 2 / 3; every
  failure is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: the new version of the paper.
- Needs the team: the research lead's new version of the paper; Soheil: RC-T1's dry run and rental.

## Iteration 154: 2026-12-31
- Stage / item: the confirmation line and the paper with A, B and D (research lead's prompt 2026-12-31j).
- Did: (1) `6d36873`: the dated "Confirmed" line below the entry on D in the pre-registration. (2) `a3b9014`: `paper/tmlr/` replaced by the
  research lead's copy (35 files, unchanged; `tables/recipe.tex` and `tables/refit.tex` are new), and the new title in `CITATION.cff` and the
  README. (3) This commit: the paper's tests follow three sentences that were reworded or moved, and the log.
- New in the text: A, B and D, all post hoc (Sections 4.2 to 4.5; the tables of the seeds, the follow-up models on PolypGen and the new
  thresholds); an entry of 30 December in the table of changes; some details moved to the appendix.
- Checked: `build_values.py` gives `values.tex` and the eleven tables byte for byte from the committed results (with Unix line endings; on
  Windows the script writes CRLF). Every macro, reference, citation and input of the text exists. The paper was not compiled here.
- Read: each new statement on A, B and D against the committed files and the pre-registration. The remarks are in the report to the research
  lead; the text was not edited.
- Tests: three tests of `tests/test_paper.py` failed on `a3b9014` alone, because the sentences they read had been reworded or moved. The typed
  numbers they check are unchanged and correct. One check went with its sentence ("four of the seven ... 16 of 19").
- No results file, tag or frozen setting changed.
- Verified: the suites ran on `a3b9014`, passed / failed / skipped: torch 1,973 / 13 / 8, pandas 2.3.3 1,729 / 9 / 31, GPTQ 43 / 2 / 3. The
  failures are those three and the known Windows-only ones; with this commit `tests/test_paper.py` passes in both environments (9 of 9).
  ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: the research lead's answer on the list.
- Needs the team: Soheil: RC-T1's dry run and rental.

## Iteration 155: 2026-12-31
- Stage / item: the corrected paper and the new front page (research lead's prompt 2026-12-31L, which replaces 31k).
- Did: (1) `d0c8a79`: `paper/tmlr/` replaced by the corrected copy (35 files, unchanged), the short title in `pyproject.toml`. (2) `8c11f74`: the
  README's record of the design moved to `docs/study_design.md`, text unchanged, one link corrected. (3) `70f7802`: the new README, five SVG
  files and `paper/readme/build_readme_images.py`, and `tests/test_readme.py`. (4) This commit: the log.
- What the research lead did with the points of iteration 154: the sentence on three seeds is out of Section 4.5, its differences are in the seed
  table; Section 4.3 says "at the deployed thresholds" and that the gap narrowed for some and widened for others; the remedy in 4.2 is to fit and
  check a new threshold first; 5.1 names the same centres, the unpruned model as yardstick and that no pruned model was reliable at 64 images, and
  "label more" is gone; 5.2 has its sentence on one seed per model back; the values for layer removal are a "range over the splits"; the table of
  new thresholds has every n and the limits; "post hoc" stands with D in the abstract, the introduction and 5.1; the change table names all three
  rules; the readings close to 10 % and the 23 pairs are in the appendix (the pairs also in 4.2); "set again" is only analysis C.
- Checked: `build_values.py` gives `values.tex` and the eleven tables byte for byte (Unix line endings). All macros, references, citations and
  inputs of the paper exist. The files of both zips are in the commits unchanged. The SVG files have no script and load nothing; the
  animation shows 66, 55, 65 and 59 dots of 100 in its four states, as the committed results give. The pictures were not drawn again here (no
  fonts, no poppler). The paper was not compiled here.
- Fresh clone on Windows: the README's rebuild command leaves `git diff` empty with Git for Windows' default (`core.autocrlf=true`). With
  `core.autocrlf=false` it lists 12 files, for their line endings only; one line in `.gitattributes`, `paper/tmlr/**/*.tex text`, would end
  that (tried in the clone, not added). On Linux the new test runs the command in CI.
- The remarks on the paper and the README are in the report to the research lead; neither text was edited.
- `research-loop` merges into `main` (`b2d4cf2`, 9 December) without conflicts. Nothing was merged and no pull request was opened.
- No results file, frozen document or tag changed.
- Verified: the suites ran on `70f7802`, passed / failed / skipped: torch 1,991 / 10 / 8, pandas 2.3.3 1,747 / 6 / 31, GPTQ 43 / 2 / 3; every failure
  is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: the research lead's answer on the remarks.
- Needs the team: Soheil: the merge into `main`; RC-T1's dry run and rental.

## Iteration 156: 2027-01-01
- Stage / item: the last corrections before `main` (research lead's prompt 2026-12-31M).
- Did: (1) `b80d175`: `paper/tmlr/` replaced (seven files change, no table). (2) `d9ee6c8`: the README, three pictures and the script that draws
  them. (3) `722927c`: `.gitattributes` with `paper/tmlr/**/*.tex text`; `git status` stays clean. (4) This commit: the log.
- Checked: `values.tex` and the eleven tables rebuild byte-identical (Unix line endings); all files of both zips are in the commits unchanged. In fresh
  clones on Windows the README's rebuild command now leaves the diff empty with `core.autocrlf` true and false. The animation shows 66, 55,
  65 and 59 dots. The changed sentences were read against the results once more; one is wrong and went to the research lead: the lists of
  images that a model could not process name the Kvasir images by the dataset's own ids, and there are more than two of them
  (`results/data/nonfinite_drop*.csv`, `results/calibration/seed*_replaced.csv`).
- `research-loop` merges into `main` without conflicts. Nothing was merged and no pull request was opened.
- No results file, frozen document or tag changed.
- Verified: the suites ran on `722927c`, passed / failed / skipped: torch 1,991 / 10 / 8, pandas 2.3.3 1,747 / 6 / 31, GPTQ 43 / 2 / 3; every failure
  is a known Windows-only one. ruff check and ruff format --check are clean.
- Commit: this iteration's last commit.
- Next: the merge.
- Needs the team: Soheil: the merge into `main`; RC-T1's dry run and rental.
