# The FBR follow-up's analysis (card RC-FU1; exploratory)

- Second factor: the recipe changes the recovery data. Its effect is reported beside the registered recovery's, never in its place, and only within the pruning family and against E2 (FBR decision file, section 15.4).
- The probe-task confound: the recovery data contain the probe task (yes / no questions about the three findings). A recipe model beating the uncompressed parent shows that part of the gain is task supervision, not restored knowledge. C3 (E2 + recipe minus registered E2) measures it on the unpruned model.
- The format confound: the recipe trains a direct yes / no answer, so the plain and decoded readouts gain through the format alone. They are format results. The decoded readout and the native-format readout are not available for the follow-up: its models decoded validation answers only, not committed, and no test answers; the committed native readout (results/exploratory/native_readout_val/) covers the registered recoveries on validation only and is not read here.
- In-sample validation: each model's operating thresholds were fitted on all of its own validation images, so its validation op_ rows are not a test.
- Exploratory, seed 0 only: no verdict, no multiplicity correction. The follow-up models are not scored on PolypGen (amendment of 2026-12-13, item 3).
- Intervals: each side's 95 % interval is the one its committed row carries; the per-finding sensitivities and specificities, ece and R have none. Each difference has a paired bootstrap interval over images (the same draws for both sides, images as clusters; RC-C1's draws, seed and percentile interval; the lesion-mask audit in a bootstrap of its own, as RC-C1's), with the count of draws where it is undefined (amendment of 2026-12-18): more than 1% undefined is not estimable. The two macro means also show their reduced draws: per finding, how many draws left it out (reading (c), confirmed 2026-12-19). No multiplicity correction: the analysis is exploratory and the intervals are descriptive, not tests. A difference whose two sides' per-probe outcomes were not both attached has no interval (not computed).

## Inputs (SHA-256)

- `E2/nobudget/seed0/metrics.csv`: 0c9d6d231c77d00a0a064a90075ef27683a285d382bc98f9ab2707782d1bd811
- `E2/nobudget/seed0/metrics_test.csv`: 9498ced0f18d36c282168964b06ea8136d627f98bcf2356f668acf393cd538a0
- `E2/nobudget/seed0/metrics_test_unfiltered.csv`: 00de30dc99ea0223de6b3713234ecd004d5304bf8f83fe4c836baab0844011c0
- `E5/activation/B2/seed0/metrics.csv`: bc706365174c3eda3707391adbf12c667d6c540cc4928f3ff73411410a3745a4
- `E5/activation/B2/seed0/metrics_test.csv`: 659974238346a6a3c17b44ddce39601746973d371fb3d103945061b6c5b1d6e5
- `E5/activation/B2/seed0/metrics_test_unfiltered.csv`: 6b135c1d46eac6b1daee9b267a48e13d38a3f2645c44a9a8fb82cea24465f77f
- `E5/magnitude/B2/seed0/metrics.csv`: 37d54608dae5a68bf0f38fc4cf3fb8a368be969a593cd1b89a40d0c3637e1c73
- `E5/magnitude/B2/seed0/metrics_test.csv`: 2716bf7afd1d2e88c5c9b12074cddbd8eb21e8dfe736a58cbdf10cf6efe37692
- `E5/magnitude/B2/seed0/metrics_test_unfiltered.csv`: 15fa6d85a26ef1404d512bebb89e72bac4245146de1f06a880b6e92987f35cb5
- `E5/taylor/B2/seed0/metrics.csv`: 256accf39ef444915495ad6cd623d781959dfdeba66996bcc9a890198efc463a
- `E5/taylor/B2/seed0/metrics_test.csv`: 408d16d0a9ec8a2aad06336af46252d344a1846d48f4134e6740ab0d6ab90d15
- `E5/taylor/B2/seed0/metrics_test_unfiltered.csv`: 284cdd7ea06560bb021c5bd4e7a961f6fa364f0b52392433a50c4bae1b9576e7
- `E5R/B2/seed0/metrics.csv`: b03b0fbb152b118f77b9d0d5ca482d1dcba4b03fb5b9b255553088637b52dde4
- `E5R/B2/seed0/metrics_test.csv`: 71f5fa67a5e9ce90f324925120251eb0d88bc29dec98faec91fa3c366d011d60
- `E5R/B2/seed0/metrics_test_unfiltered.csv`: cae37aae399e87d02258c2fb6bf6d8e609f231b63f746e5a0bd7c29ce996ed0f
- `E6/B2/seed0/metrics.csv`: 6623d2b5a8ba426fbef995b8c378830d0b0b69b521971e455f1edddbff73c1e9
- `E6/B2/seed0/metrics_test.csv`: 4b926c727cd29be6a14e139b39145c54bceb167ee0be758cb107f9ee225194b9
- `E6/B2/seed0/metrics_test_unfiltered.csv`: fd82cd544dc184e4677413f8be262a04f6549b2f4dc02139a5192c46d713e2c4
- `E7/B2/seed0/metrics.csv`: 7eb205c7cead2fe12800a80a6a3fde362fc974f22a1ebf9d5e0cac58d83a1bac
- `E7/B2/seed0/metrics_test.csv`: c5d76409093340b3a64cb96cf38cdeea18609f8da7a55baf36f9cc1ac053e706
- `E7/B2/seed0/metrics_test_unfiltered.csv`: 443ede9afc80f097f60cd14af3a9806dd8158285e89a1f253acf3b3bb2204af5
- `E7U/B2/seed0/metrics.csv`: 7bc68564136fe4d2f0de4c84edde231233e7ca68d5b1ef14913b0f465da1ad20
- `E7U/B2/seed0/metrics_test.csv`: 4c16f858fd54a6857dac472669ab7d33b3097676065bb06c91d26fcf0406a178
- `E7U/B2/seed0/metrics_test_unfiltered.csv`: c68673738ea21cedc5de75f3f58de133bf36499e3d527b003469d09e8349eed3
- `exploratory/fbr_followup/E2/followup_metrics.csv`: ee3071e97d0f2898d4fed24406fbf83df798c7fd13731f3fc7ad04f976be740c
- `exploratory/fbr_followup/E2/followup_metrics_test.csv`: 29595266994ea3de5750c66f1c930773fe9a82c9c2d3dbfdf67ceb16757784b6
- `exploratory/fbr_followup/E2/followup_metrics_test_unfiltered.csv`: 4eb4066026eae6939e09ce903ddeb453de3e6ed769af5f55673176a1a7a258ee
- `exploratory/fbr_followup/E5R/followup_metrics.csv`: 50ffd8b6105e7b7cc0329a49f7bfbdda6e4530ce7d37c7b99d7f845a2f5def33
- `exploratory/fbr_followup/E5R/followup_metrics_test.csv`: e8cf688ae75d4ac8d12085eab033a85d7813cb24d5dcb08e55514b6558f717f3
- `exploratory/fbr_followup/E5R/followup_metrics_test_unfiltered.csv`: 87228d246fabd16cbc666895bd24b710c0c2692df8aec3f0f1a0b48912836e21
- `exploratory/fbr_followup/E5_activation/followup_metrics.csv`: ba3e6a2965d209ccc40d64f406ee2e9c5c0cfb05295254be4b39cf58f34e4d46
- `exploratory/fbr_followup/E5_activation/followup_metrics_test.csv`: 932471b5339fbe5e10ccf46f5404435ab72a1e7883ceb505dd08835cdc58c9e7
- `exploratory/fbr_followup/E5_activation/followup_metrics_test_unfiltered.csv`: d18cf69a43687992e3220f02cf4c203890ccfdfacafb25e5449aaae1c0e75aa6
- `exploratory/fbr_followup/E5_magnitude/followup_metrics.csv`: 1d9cd1fa1855e99d3b56625cd6685e643b46880636eab6b60634fe77285bde81
- `exploratory/fbr_followup/E5_magnitude/followup_metrics_test.csv`: 125e71cfdea28a5a09d2cfd70a0528c70b518061792af9e2baf73039c614d57a
- `exploratory/fbr_followup/E5_magnitude/followup_metrics_test_unfiltered.csv`: f8299298f79e8ce17dd0489f5e647cc380035dfdc1b06d972ce038438ff43220
- `exploratory/fbr_followup/E5_taylor/followup_metrics.csv`: a0d66744281a86f9da6e8932bdf133f7639d1e688645052bb7ea989515d7aa5a
- `exploratory/fbr_followup/E5_taylor/followup_metrics_test.csv`: 4eead1e923b129c2f4ff2331e0957b7a5694d93b4db1b0e7a19c865700f8ede5
- `exploratory/fbr_followup/E5_taylor/followup_metrics_test_unfiltered.csv`: 3194a753498302375bbf126a803e7727ccce3b7a6cad4b29cfbb8553c0730689
- `exploratory/fbr_followup/E6/followup_metrics.csv`: dd7363bbb60538c2aee3f0a3f92cbac748d861d32c92638edba24cb502cf92ef
- `exploratory/fbr_followup/E6/followup_metrics_test.csv`: c712759fa70b0b9060ff6c2fe108fb65028d6b9d9eabe0f411195897eb4aee63
- `exploratory/fbr_followup/E6/followup_metrics_test_unfiltered.csv`: e4695b062d838e73b9d9d4d39f1e8a7180e35fb9d37b7f420a18af46749512ad
- `exploratory/fbr_followup/E7/followup_metrics.csv`: a4d8faf8693f7af7a598ec217915787da294b1087174342102d4283a2e7c5215
- `exploratory/fbr_followup/E7/followup_metrics_test.csv`: 075e9c11ee597eb509aa4cd8b581bc5c09c88a34b352608b0b493e0b8b73ff27
- `exploratory/fbr_followup/E7/followup_metrics_test_unfiltered.csv`: 6153133e06439cdf732336345e74286558fd2730afbd925d15d2f70af06a665c
- `exploratory/fbr_followup/E7U/followup_metrics.csv`: bdc2b02b9419188af6957525ef3ac260f06e5cd43fd562dd2412c45b75ad9993
- `exploratory/fbr_followup/E7U/followup_metrics_test.csv`: 12ca79eeb6aa6c5ef38187080acc48eedfa52d555ee12bef4210bd33d8bd055e
- `exploratory/fbr_followup/E7U/followup_metrics_test_unfiltered.csv`: 80fd78ed827cf62be5347af01f9ae1e0c5a9e9bf0721ccc9715bf07318b0fa50

## Not available (0 of 1056 rows)

- none

## Paired intervals (card RC-FU1, section 5)

- draws: 10000 (evaluation.bootstrap_resamples)
- interval: percentile, 95 % (evaluation.ci_level)
- seed: 0 (compare_stage.BOOTSTRAP_SEED)
- clusters: images (probe sample ids); the lesion-mask audit in a bootstrap of its own, audit images as clusters, the same draws count and seed (as RC-C1)
- undefined draws: counted; more than 1% undefined: not estimable (amendment of 2026-12-18)
- reduced draws: for the two macro means, per finding, the draws that left it out (reading (c), confirmed 2026-12-19); they do not affect reporting
- outcome files found: 24 of the follow-up, 72 registered (all runs found)
- splits stopped (probes differ): none

## Intervals not computed (0 of 1056 rows)

- none
