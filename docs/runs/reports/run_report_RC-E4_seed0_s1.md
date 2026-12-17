### RC-E4 run report (seed 0)

- Run by / date: <your name> / 2026-12-05 01:08 (UTC)
- Commit actually used: a6741a33fa6f2ab87b9228a78fdaef4db059275e
- Hardware: Tesla T4, Tesla T4
- Library versions: python 3.13.16; pyyaml 6.0.3 (needs >=6.0); numpy 2.2.6 (needs >=1.24); pandas 2.3.3 (needs >=2.0); scipy 1.16.3 (needs >=1.10); scikit-learn 1.6.1 (needs >=1.3); matplotlib 3.10.0 (needs >=3.7); pillow 13.0.0 (needs >=9.1); torch 2.11.0+cu130 (needs >=2.8); torchvision 0.26.0+cu130 (needs >=0.23); transformers 5.19.0 (needs ==5.19.0); peft 0.21.2 (needs ==0.21.2); accelerate 1.15.0 (needs >=1.0); torchao 0.18.0 (needs >=0.16.0); gptqmodel 7.6.0 (needs ==7.6.0); bitsandbytes 0.50.2 (needs ==0.50.2); optimum 2.3.1 (needs >=1.24.0)
- Inputs verified: shared data /kaggle/input/datasets/soheiljafarifard/medcompress-data/medcompress_data (commit 4038a6bb4276ed9ce4dda2bbc8d542d074f544af); E0 teacher_cache /kaggle/input/datasets/soheiljafarifard/e0-teacher-cache/handoff/E0_teacher_cache
- Per step (wall time, status):
  - run E4 seed0: 231.4 min, paused (exit code 8)
- Peak GPU memory (from the results files):
  - none recorded
- Hand-offs (save the whole handoff folder of this session as ONE private Kaggle dataset; each folder inside is found by its manifest; write its name here):
  - E4_seed0_resume: /kaggle/working/handoff/E4_seed0_resume (5 files, 0.62 GB); make it a private dataset
- Results files to commit (1; copies in /kaggle/working/results_to_commit):
  - results/E4/nobudget/seed0/environment.json
- Saved as a dataset (--save-dataset): soheiljafarifard/e4-seed0-s1 (6 files, names and sizes match the source); SHARE: not shared (MEDCOMPRESS_SHARE_WITH unset); share it on Kaggle if another account needs it
- Anything unusual: ignored: E2 seed 0 adapter at /kaggle/input/datasets/soheiljafarifard/e2-seed0-adapter/handoff/E2_seed0_adapter: not read by RC-E4; ignored; run E4 seed0: paused on the session limit, state saved; run the card again with the resume hand-off attached; hand-off E4_seed0_quantized: not written yet: ['E4/nobudget/seed0/quantized']; hand-off E4_seed0_outcomes: not written yet: ['E4/nobudget/seed0']
- Outcome: PAUSED: run E4 seed0 saved its state on the session limit; run the card again with the resume hand-off attached
