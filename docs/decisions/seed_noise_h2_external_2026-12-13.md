# Amendment of 2026-12-13 (research lead; approved by Soheil and Amir): seed noise, H2's arm and the external test's scope

**Status:** recorded and committed on 2026-12-13, before any run it allows starts and before
any PolypGen file exists. No test-split number was read by the research lead or by the agent
before it. Recorded in the pre-registration, section 10 (amendment of 2026-12-13), with a
pointer from section 11, item 12.

## 1. What is decided

**The futility stop stands.** Seed 0 stays exploratory, and nothing below makes any claim
confirmatory again.

1. **Seed-noise yardstick (exploratory).** Seeds 1 and 2 of **E2**, **E7 at B2** and the
   comparator **E5 magnitude at B2** run. This is the 3-seed set the pre-registration planned
   (section 11, item 12). Its purpose is the yardstick of item 12.6: a single-seed difference
   smaller than E7 at B2's spread over its 3 seeds is reported as within run-to-run noise. The
   three arms also get their own 3-seed rows (per-image outcomes averaged over the seeds, the
   image bootstrap; the seed means and SDs beside them). These rows are exploratory and are not
   used for any H1-H3 verdict.
2. **H2's pruning arm on the external test.** By the rule in the code (`matched_budget` and
   `rank` in `compare_stage.py` and `seed_plan.py`), E3 `w8`'s measured peak (4,915,454,496
   bytes) is nearest the **B3** target (5,121,177,395.2 bytes; B2 5,953,608,908.8; B1
   6,786,040,422.4), and the best generic arm at B3 on validation (seed 0) is **E5
   activation**. Confirmed by the code's own functions on 2026-12-13 (section 3).
   - Its seed-0 model was never saved. It runs again at seed 0, and this time the pruned model
     is saved.
   - **Reproduction check:** the rerun's validation probe rows are compared with the committed
     `results/E5/activation/B3/seed0/metrics.csv` (the check X1b used, on validation): the
     number of rows compared and the largest difference are reported.
   - **Rule, fixed now:** if the rows are identical, the rerun's model is the seed-0 model. If
     they differ, the committed internal rows stay as they are, the rerun's model is used only
     for the external test, and the paper states the difference and its size.
   - H2 stays single-seed on both sides and exploratory, read against the yardstick. The H2
     flag in `choices.json` stays.
3. **The external test's scope (PolypGen).** These 28 models are scored:
   - the 21 saved models: E0, E1, E2, E10, E3 `w4`, `w8`, `w8a8`, `awq_w4`, E9, E5 magnitude /
     activation / Taylor at B2, E6 B2, E7 B2, E5R B2, E7U B2, E7 B1, E7 B3, E8 B2, E10Q, E4;
   - the 6 seed models: E2, E7 B2 and E5 magnitude B2, seeds 1 and 2;
   - E5 activation B3 seed 0 (item 2).

   **Deviation, stated in the amendment:** the pre-registration says every model is scored on
   the three tests. The models whose weights were never saved are scored on the internal tests
   only, and the paper lists them as a limitation: E5 x 3 and E6 at B1 and B3 (except E5
   activation B3), A1-A6, E8 B1 and B3. The FBR follow-up models are not scored on the external
   test.
4. **Every new model is saved as a hand-off**, and each run saves its own dataset.
5. **Not run (recorded):** A1 seeds 1 and 2, E3 `w8` seeds 1 and 2, E5 activation B3 seeds 1
   and 2, E8 B1 / B3 rebuilt, and E5 / E6 at B1 / B3 rerun (apart from item 2). None can be
   added once any external-test result exists.

## 2. Notes recorded with the amendment (agent, 2026-12-13; for the research lead)

- **Where it is recorded.** The pre-registration's section 11 is "Amendments before the
  freeze"; changes after the freeze go to section 10 by the document's own rule. The full
  entry is in section 10; item 12 of section 11 points to it.
- **The count of models scored internally only.** Enumerated from the registry: 42 registered
  arms; A4 `n128` is E7 at B2 itself (`registry.SAME_AS_E7`); 22 seed-0 models have saved
  weights (the 21 of item 3 and E5 activation B3). That leaves **19 distinct models**: E5
  magnitude B1, B3, E5 activation B1, E5 Taylor B1, B3, E6 B1, B3 (7); A1, A2, A3, A4 `n32`,
  `n64`, `n256`, A5 `logprob_drop`, `kl`, A6 `layers_only`, `heads_channels` (10); E8 B1, B3
  (2). The amendment's 20 counts A4 `n128` as its own arm.
- **The yardstick's "spread" is not defined in item 12.6** (SD or range; which metric; which
  test; derived rows). **Proposed, for the research lead to confirm before any seed-1 or
  seed-2 test outcome exists:** per test (internal filtered, internal unfiltered, external) and
  per metric (the headline accuracy, the small-finding recall, the rare-group recall, the ECE),
  the spread is the range (largest minus smallest) of E7 at B2's three per-seed values; for
  `drop_gap`, the range of E7 seed k against E2 seed k over k = 0, 1, 2. A single-seed `diff:`
  row of the same metric on the same test is "within run-to-run noise" when its absolute
  observed value is smaller than that spread. The code implements this proposal (written as
  rows, so a different definition changes only the rows' rule).
  **Confirmed and fixed by the research lead on 2026-12-13, before any seed-1 or seed-2
  outcome existed** (pre-registration section 10, the amendment's last paragraph).
- **With 3 seeds the range is a rough spread.** The paper reports it as descriptive and
  attaches no test or p-value to "within noise".
- **The rerun of E5 activation B3 does not repeat the internal tests.** The committed test rows
  and the saved test outcomes of `e5-act-b3-seed0` stay the seed-0 ones. A second copy is
  either redundant (identical validation) or a different model whose internal test numbers the
  amendment does not use, and two different copies of one run's outcomes stop RC-EX1. If the
  validation rows differ, the external test of that model uses the rerun's own validation
  thresholds (its operating point), as every other model does.
- **Calibration lists of seeds 1 and 2.** The amendment of 2026-11-13 needs
  `results/calibration/seed<k>_replaced.csv`, made with E2 seed k, before any pruning arm of
  seed k runs. Each E2 seed session makes it (128 images), and it is committed before round 2.

## 3. The H2 ordering, from the code (2026-12-13)

`matched_budget(load_results("results"))`: budget **B3**, E3 `w8` peak 4,915,454,496, relative
gap -0.0402. `rank(scores_from_rows(..., budget="B3"))`, validation seed 0:

| Place | Arm | (i) op small-finding recall | (ii) op mask-positive recall | (iii) small margin mean |
|---|---|---|---|---|
| 1 | E5 activation | 1.0 | 1.0 | 9.856 |
| 2 | E5 Taylor | 1.0 | 1.0 | 7.502 |
| 3 | E5 magnitude | 1.0 | 1.0 | 5.888 |
| 4 | E6 | 0.692 | 0.779 | 0.267 |

Decided by (iii). Validation numbers only.
