# Exploratory analyses A and B (amendment of 2026-11-20)

Written by `scripts/exploratory_analysis.py` from the attached outcome files. Exploratory: outside H1-H4, no verdicts, no multiplicity correction.

## Outcomes found

| run | family | val | test | test_unfiltered | audit margins (val / test / unfiltered) |
|---|---|---|---|---|---|
| A1@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A2@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A3@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A4:n256@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A4:n32@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A4:n64@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A5:kl@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A5:logprob_drop@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A6:heads_channels@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| A6:layers_only@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E0 seed0 |  | 1 | 1 | 1 | 1 / 1 / 1 |
| E1 seed0 | distillation | 1 | 1 | 1 | 1 / 1 / 1 |
| E10 seed0 | native_small | 1 | 1 | 1 | 1 / 1 / 1 |
| E10Q seed0 | native_small | 1 | 1 | 1 | 1 / 1 / 1 |
| E2 seed0 |  | 1 | 1 | 1 | 1 / 1 / 1 |
| E3:awq_w4 seed0 | quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E3:w4 seed0 | quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E3:w8 seed0 | quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E3:w8a8 seed0 | quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E4 seed0 | quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:activation@B1 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:activation@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:activation@B3 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:magnitude@B1 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:magnitude@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:magnitude@B3 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:taylor@B1 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:taylor@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5:taylor@B3 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E5R@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E6@B1 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E6@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E6@B3 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E7@B1 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E7@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E7@B3 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E7U@B2 seed0 | pruning | 1 | 1 | 1 | 1 / 1 / 1 |
| E8@B1 seed0 | pruning_quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E8@B2 seed0 | pruning_quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E8@B3 seed0 | pruning_quantization | 1 | 1 | 1 | 1 / 1 / 1 |
| E9 seed0 |  | 1 | 1 | 1 | 1 / 1 / 1 |

## Files

- `inventory.csv`: 41 rows
- `plain_vs_operating.csv`: 1640 rows
- `recalibration.csv`: 6888 rows
- `recalibration_summary.csv`: 82 rows
- `mask_audit_operating.csv`: 123 rows
- `flips.csv`: 3840 rows
- `jaccard_arms.csv`: 3120 rows
- `jaccard_families.csv`: 40 rows
- `exemplars.csv`: 40 rows
- `audit_nonfinite.csv`: 123 rows
- `audit_sensitivity.csv`: 123 rows
- `native_readout.csv`: 216 rows
- `first_tokens.csv`: 324 rows
