# FBR pilot (validation, B2, seed 0)

Exploratory (pre-registration section 10, amendment of 2026-11-22). Gate in percentage points against each arm's registered recovery; cross-fitted operating points; a failed gate is a result.

- runs: E5_activation, E5_activation_sampling_only, E5_magnitude, E7
- folds: 3; findings without an operating point: none
- gate passed (E5 magnitude and E5 activation both pass): yes
- sampling-only against FBR on E5:activation: delta R interval [-30.2, -10.8] points; distinguishable
- mask audit, sensitivity: audit probes with a non-finite masked image dropped (union over arms) (note of 2026-11-25; `pilot_mask_audit_sensitivity.csv`, beside the as-written `pilot_mask_audit.csv`): 1 audit probes dropped; union over FBR:E5_activation, E5:activation@B2, FBR:E5_activation_sampling_only, FBR:E5_magnitude, E5:magnitude@B2, FBR:E7, E7@B2; not evaluable (no audit margins): none
- the sensitivity version is a report only: no gate item of section 7 uses the audit, so the verdict, `pilot_verdict.csv` and the recipe reading of section 15.1 do not change
