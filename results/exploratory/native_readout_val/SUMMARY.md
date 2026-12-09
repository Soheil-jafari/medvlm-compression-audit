# Native-format readout on validation (exploratory)

Final parser recorded 2026-12-02 (rules: no_word, evidence_or_yes, count_noun, noun_present, presence_of). Validation only; the plain and operating-point columns are the committed pre-registered readouts.

| Run | Finding | Native yes-rate | Native sens | Native spec | Native BA | Native unparsed / probes | Pre-reg. parser unparsed | Plain yes-rate | Plain BA | Op yes-rate | Op BA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 seed0 | polyp | 0.361 | 0.781 | 1.000 | 0.890 | 0 / 227 | 82 | 0.106 | 0.614 | 0.489 | 0.975 |
| E2 seed0 | ulcerative_colitis | 1.000 | 1.000 | 0.000 | 0.500 | 0 / 227 | 227 | 0.013 | 0.518 | 0.132 | 0.611 |
| E2 seed0 | oesophagitis | 0.467 | 0.973 | 0.632 | 0.802 | 0 / 227 | 106 | 0.009 | 0.527 | 0.185 | 0.922 |
| E2 seed0 | macro | 0.609 | 0.918 | 0.544 | 0.731 | 0 / 681 | 415 | 0.043 | 0.553 | 0.269 | 0.836 |
| E5:magnitude@B2 seed0 | polyp | 0.396 | 0.848 | 0.992 | 0.920 | 0 / 227 | 90 | 0.000 | 0.500 | 0.485 | 0.971 |
| E5:magnitude@B2 seed0 | ulcerative_colitis | 0.978 | 0.965 | 0.014 | 0.489 | 0 / 227 | 222 | 0.000 | 0.500 | 0.040 | 0.487 |
| E5:magnitude@B2 seed0 | oesophagitis | 0.833 | 1.000 | 0.200 | 0.600 | 0 / 227 | 189 | 0.000 | 0.500 | 0.115 | 0.706 |
| E5:magnitude@B2 seed0 | macro | 0.736 | 0.937 | 0.402 | 0.670 | 0 / 681 | 501 | 0.000 | 0.500 | 0.213 | 0.721 |
| E5:activation@B2 seed0 | polyp | 0.396 | 0.857 | 1.000 | 0.929 | 0 / 227 | 90 | 0.000 | 0.500 | 0.485 | 0.971 |
| E5:activation@B2 seed0 | ulcerative_colitis | 1.000 | 1.000 | 0.000 | 0.500 | 0 / 227 | 227 | 0.000 | 0.500 | 0.048 | 0.499 |
| E5:activation@B2 seed0 | oesophagitis | 0.467 | 1.000 | 0.637 | 0.818 | 0 / 227 | 106 | 0.000 | 0.500 | 0.172 | 0.882 |
| E5:activation@B2 seed0 | macro | 0.621 | 0.952 | 0.546 | 0.749 | 0 / 681 | 423 | 0.000 | 0.500 | 0.235 | 0.784 |
| E5:taylor@B2 seed0 | polyp | 0.335 | 0.724 | 1.000 | 0.862 | 0 / 227 | 76 | 0.057 | 0.562 | 0.471 | 0.956 |
| E5:taylor@B2 seed0 | ulcerative_colitis | 1.000 | 1.000 | 0.000 | 0.500 | 0 / 227 | 227 | 0.000 | 0.500 | 0.048 | 0.499 |
| E5:taylor@B2 seed0 | oesophagitis | 0.269 | 0.757 | 0.826 | 0.792 | 0 / 227 | 61 | 0.000 | 0.500 | 0.141 | 0.787 |
| E5:taylor@B2 seed0 | macro | 0.535 | 0.827 | 0.609 | 0.718 | 0 / 681 | 364 | 0.019 | 0.521 | 0.220 | 0.747 |
| E6@B2 seed0 | polyp | 0.361 | 0.771 | 0.992 | 0.882 | 0 / 227 | 82 | 0.000 | 0.500 | 0.454 | 0.937 |
| E6@B2 seed0 | ulcerative_colitis | 0.877 | 0.894 | 0.134 | 0.514 | 0 / 227 | 199 | 0.000 | 0.500 | 0.035 | 0.481 |
| E6@B2 seed0 | oesophagitis | 0.066 | 0.000 | 0.921 | 0.461 | 0 / 227 | 15 | 0.000 | 0.500 | 0.040 | 0.476 |
| E6@B2 seed0 | macro | 0.435 | 0.555 | 0.682 | 0.619 | 0 / 681 | 296 | 0.000 | 0.500 | 0.176 | 0.632 |
| E5R@B2 seed0 | polyp | 0.383 | 0.829 | 1.000 | 0.914 | 0 / 227 | 87 | 0.000 | 0.500 | 0.467 | 0.952 |
| E5R@B2 seed0 | ulcerative_colitis | 1.000 | 1.000 | 0.000 | 0.500 | 0 / 227 | 227 | 0.000 | 0.500 | 0.101 | 0.569 |
| E5R@B2 seed0 | oesophagitis | 0.683 | 0.973 | 0.374 | 0.673 | 0 / 227 | 155 | 0.000 | 0.500 | 0.079 | 0.598 |
| E5R@B2 seed0 | macro | 0.689 | 0.934 | 0.458 | 0.696 | 0 / 681 | 469 | 0.000 | 0.500 | 0.216 | 0.706 |
| E7@B2 seed0 | polyp | 0.300 | 0.648 | 1.000 | 0.824 | 0 / 227 | 0 | 0.300 | 0.824 | 0.467 | 0.952 |
| E7@B2 seed0 | ulcerative_colitis | 0.013 | 0.012 | 0.986 | 0.499 | 0 / 227 | 0 | 0.013 | 0.499 | 0.035 | 0.481 |
| E7@B2 seed0 | oesophagitis | 0.101 | 0.514 | 0.979 | 0.746 | 0 / 227 | 0 | 0.110 | 0.741 | 0.145 | 0.801 |
| E7@B2 seed0 | macro | 0.138 | 0.391 | 0.988 | 0.690 | 0 / 681 | 0 | 0.141 | 0.688 | 0.216 | 0.744 |
| E7U@B2 seed0 | polyp | 0.278 | 0.600 | 1.000 | 0.800 | 0 / 227 | 0 | 0.313 | 0.838 | 0.476 | 0.961 |
| E7U@B2 seed0 | ulcerative_colitis | 0.000 | 0.000 | 1.000 | 0.500 | 0 / 227 | 0 | 0.004 | 0.496 | 0.048 | 0.499 |
| E7U@B2 seed0 | oesophagitis | 0.097 | 0.514 | 0.984 | 0.749 | 0 / 227 | 0 | 0.101 | 0.746 | 0.159 | 0.841 |
| E7U@B2 seed0 | macro | 0.125 | 0.371 | 0.995 | 0.683 | 0 / 681 | 0 | 0.140 | 0.694 | 0.228 | 0.767 |

Probes differing from the committed ones: none
