### RC-X2S run report

- Run by / date: <your name> / 2026-12-24 18:08 (UTC)
- Commit actually used: 65c4480234f97c1bbf489be89dc3d52617e2fcf8
- Hardware: Tesla T4, Tesla T4
- Library versions: python 3.13.16; pyyaml 6.0.3 (needs >=6.0); numpy 2.2.6 (needs >=1.24); pandas 2.3.3 (needs >=2.0); scipy 1.16.3 (needs >=1.10); scikit-learn 1.6.1 (needs >=1.3); matplotlib 3.10.0 (needs >=3.7); pillow 13.0.0 (needs >=9.1); torch 2.11.0+cu130 (needs >=2.8); torchvision 0.26.0+cu130 (needs >=0.23); transformers 5.19.0 (needs ==5.19.0); peft 0.21.2 (needs ==0.21.2); accelerate 1.15.0 (needs >=1.0); torchao 0.18.0 (needs >=0.16.0); gptqmodel 7.6.0 (needs ==7.6.0); tokenicer 0.0.23 (needs ==0.0.23); bitsandbytes 0.50.2 (needs ==0.50.2); optimum 2.3.1 (needs >=1.24.0)
- Inputs verified: shared data /kaggle/input/datasets/soheiljafarifard/medcompress-data/medcompress_data (commit 4038a6bb4276ed9ce4dda2bbc8d542d074f544af); E2 seed 0 adapter /kaggle/input/datasets/soheiljafarifard/e2-seed0-adapter/handoff/E2_seed0_adapter; E3 awq_w4 seed 0 quantized /kaggle/input/datasets/alexbd79/e3-seed0-awq/handoff/E3_seed0_awq_w4_quantized
- Per step (wall time, status):
  - external test E3 awq_w4 seed0: 92.5 min, ok
- Peak GPU memory (from the results files):
  - none recorded
- Hand-offs (save the whole handoff folder of this session as ONE private Kaggle dataset; each folder inside is found by its manifest; write its name here):
  - E3_seed0_awq_w4_external_outcomes: /kaggle/working/rows/E3-awq_w4-s0/handoff/E3_seed0_awq_w4_external_outcomes (1 files, 0.00 GB); make it a private dataset
- Results files to commit (3; copies in /kaggle/working/rows/E3-awq_w4-s0/results_to_commit):
  - results/E3/awq_w4/nobudget/seed0/environment.json
  - results/E3/awq_w4/nobudget/seed0/metrics_external.csv
  - results/E3/awq_w4/nobudget/seed0/metrics_external_intervals.json
- Saved as a dataset (--save-dataset): stamir/x2s-e3-awq-w4-s0 (2 files, names and sizes match the source); SHARE OK shared (read) with soheiljafarifard
- Anything unusual: ignored: E3 awq_w4 seed 0 outcomes at /kaggle/input/datasets/alexbd79/e3-seed0-awq/handoff/E3_seed0_awq_w4_outcomes: not read by RC-X2S; ignored
- Outcome: all steps ok
