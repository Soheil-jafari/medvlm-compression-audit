### RC-E4 run report (seed 0)

- Run by / date: <your name> / 2026-12-13 01:32 (UTC)
- Commit actually used: 720501d76153d3f357c2690be13d14c882f1a692
- Hardware: Tesla T4, Tesla T4
- Library versions: python 3.13.16; pyyaml 6.0.3 (needs >=6.0); numpy 2.2.6 (needs >=1.24); pandas 2.3.3 (needs >=2.0); scipy 1.16.3 (needs >=1.10); scikit-learn 1.6.1 (needs >=1.3); matplotlib 3.10.0 (needs >=3.7); pillow 13.0.0 (needs >=9.1); torch 2.11.0+cu130 (needs >=2.8); torchvision 0.26.0+cu130 (needs >=0.23); transformers 5.19.0 (needs ==5.19.0); peft 0.21.2 (needs ==0.21.2); accelerate 1.15.0 (needs >=1.0); torchao 0.18.0 (needs >=0.16.0); gptqmodel 7.6.0 (needs ==7.6.0); bitsandbytes 0.50.2 (needs ==0.50.2); optimum 2.3.1 (needs >=1.24.0)
- Inputs verified: shared data /kaggle/input/datasets/soheiljafarifard/medcompress-data/medcompress_data (commit 4038a6bb4276ed9ce4dda2bbc8d542d074f544af); E0 teacher_cache /kaggle/input/datasets/soheiljafarifard/e0-teacher-cache/handoff/E0_teacher_cache; E4 seed 0 resume /kaggle/input/datasets/soheiljafarifard/e4-seed0-s2/handoff/E4_seed0_resume
- Per step (wall time, status):
  - run E4 seed0: 467.8 min, failed (exit code 1)
- Peak GPU memory (from the results files):
  - results/E4/nobudget/seed0/metrics.csv: train_peak_gpu_bytes = 12,765,958,656
- Hand-offs (save the whole handoff folder of this session as ONE private Kaggle dataset; each folder inside is found by its manifest; write its name here):
  - E4_seed0_quantized: /kaggle/working/handoff/E4_seed0_quantized (2 files, 1.47 GB); make it a private dataset
- Results files to commit (2; copies in /kaggle/working/results_to_commit):
  - results/E4/nobudget/seed0/environment.json
  - results/E4/nobudget/seed0/metrics.csv
- Saved as a dataset (--save-dataset): not saved (e4-seed0-s3): the card did not end ok
- Anything unusual: run E4 seed0: exit code 1; the card stopped here; hand-off E4_seed0_outcomes: not written yet: ['E4/nobudget/seed0']
- Outcome: FAILED: run E4 seed0: failed (exit code 1)
