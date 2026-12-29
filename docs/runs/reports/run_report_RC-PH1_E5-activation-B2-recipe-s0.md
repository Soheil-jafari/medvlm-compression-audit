### RC-PH1 run report

- Run by / date: <your name> / 2026-12-27 20:12 (UTC)
- Commit actually used: 4667e9f9061caa203933a1b3ce70f3c94ecf0bfc
- Hardware: Tesla T4, Tesla T4
- Library versions: python 3.13.16; pyyaml 6.0.3 (needs >=6.0); numpy 2.2.6 (needs >=1.24); pandas 2.3.3 (needs >=2.0); scipy 1.16.3 (needs >=1.10); scikit-learn 1.6.1 (needs >=1.3); matplotlib 3.10.0 (needs >=3.7); pillow 13.0.0 (needs >=9.1); torch 2.11.0+cu130 (needs >=2.8); torchvision 0.26.0+cu130 (needs >=0.23); transformers 5.19.0 (needs ==5.19.0); peft 0.21.2 (needs ==0.21.2); accelerate 1.15.0 (needs >=1.0); torchao 0.18.0 (needs >=0.16.0); optimum 2.3.1 (needs >=1.24.0)
- Inputs verified: shared data /kaggle/input/datasets/soheiljafarifard/medcompress-data/medcompress_data (commit 4038a6bb4276ed9ce4dda2bbc8d542d074f544af); E2 seed 0 adapter /kaggle/input/datasets/soheiljafarifard/e2-seed0-adapter/handoff/E2_seed0_adapter; sampling_only:E5_activation activation B2 seed 0 adapter /kaggle/input/datasets/soheiljafarifard/fbrf-e5-activation-seed0/handoff/FBRF_E5_activation_seed0_model
- Per step (wall time, status):
  - external test E5-activation-B2-recipe-s0: 75.9 min, ok
- Peak GPU memory (from the results files):
  - none recorded
- Hand-offs (save the whole handoff folder of this session as ONE private Kaggle dataset; each folder inside is found by its manifest; write its name here):
  - E5_activation_B2_recipe_seed0_post_hoc_external_outcomes: /kaggle/working/rows/E5-activation-B2-recipe-s0/handoff/E5_activation_B2_recipe_seed0_post_hoc_external_outcomes (1 files, 0.00 GB); make it a private dataset
- Results files to commit (2; copies in /kaggle/working/rows/E5-activation-B2-recipe-s0/results_to_commit):
  - results/exploratory/post_hoc/E5_activation_B2_recipe_seed0/post_hoc_external_test.csv
  - results/exploratory/post_hoc/E5_activation_B2_recipe_seed0/post_hoc_external_test_intervals.json
- Saved as a dataset (--save-dataset): soheiljafarifard/ph-e5-activation-b2-recipe-s0 (2 files, names and sizes match the source); SHARE OK shared (read) with stamir
- Anything unusual: ignored: sampling_only:E5_activation activation B2 seed 0 outcomes at /kaggle/input/datasets/soheiljafarifard/fbrf-e5-activation-seed0/handoff/FBRF_E5_activation_seed0_tests: not read by RC-PH1; ignored
- Outcome: all steps ok
