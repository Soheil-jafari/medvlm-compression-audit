# The yes/no readout and E2's answer format: a native-format readout (2026-11-25)

**Status:** exploratory note, at the research lead's request, committed **before** anything is
computed with the readout below. The pre-registered metrics, the pre-registered parser
(`clinical.parse_yes_no`) and the plain answer stay as they are; nothing here changes a
pre-registered result.

## What FBR cell (ii) showed (training probes, E2 seed 0)

On the schedule's 942 training probes (471 positive, 471 negative), E2's greedy first answer
token is never a yes spelling:

| Label | First token: yes spelling | "No" | another token |
|---|---|---|---|
| Positive | 0 | 29 | 442 |
| Negative | 0 | 278 | 193 |

The other tokens over both labels: "e" 630, "!" 4, "pol" 1 (the diagnosis does not split them by
label).

E2 answers in the dataset's descriptive style: "evidence of polypoid lesion" / "No evidence of
polypoid lesion" (and "evidence of ulcerative colitis" also for the ulcerative-colitis negatives
shown). The pre-registered parser leaves 443 of the positives and 193 of the negatives unparsed
(the rest parse as "no"). Four probes have a non-finite E2 margin, most likely the four "!" first
tokens (argmax of NaN logits returns token 0); their labels are not recorded. Each schedule probe
is used once, so at most 4 of the 157 FBR updates are skipped by the rule of 2026-11-25.

## What this means for the readouts (the research lead's reading, checked)

- **The plain answer** (log p(yes) >= log p(no), pooled over the single-token spellings at the
  first answer position) compares a token E2 never produces ("yes") with one it produces only
  when its answer begins "No evidence". It answers "yes" only when p("No") falls below p(yes),
  which almost never happens: this explains E2's low plain yes-rates (0.106 / 0.013 / 0.009) and
  plain macro balanced accuracy (0.553). Its high AUROC remains, because p("No") falls on
  positives: **the margin is a valid ranking signal; its sign is not a valid yes/no answer for a
  model trained on this answer format.**
- **The operating point** (a per-finding threshold on the margin at specificity 0.95, fitted per
  arm) reads the ranking, not the sign, and is not affected in this way.
- **Gate 2's "silent collapse"** (plain yes-rate 0 for E5 magnitude, E5 activation, E6) is
  therefore at least partly a readout artifact over a real change. Which part cannot be told
  without the arms' decoded answers: do they answer "No evidence of ..." to every positive (a real
  collapse of the answer) or "evidence of ..." that the yes/no readout cannot see?
- **E7's plain advantage** (yes-rate 0.709, plain macro BA 0.688, the best ECE at Gate 2) may come
  from its criterion, which scores units by the yes/no answer tokens' log-probability on the same
  probe template, i.e. by exactly this readout; it may not reflect better-preserved knowledge.
  This is settled before exploratory addition A's plain-answer results are interpreted and before
  the paper uses the words "silent collapse".

## The native-format readout (exploratory)

**(a) The parser** (`evaluation/native_readout.py`), threshold-free, on the decoded free answer to
a probe: lower-cased, leading non-letters dropped;

- starts with the word "no" ("no evidence ...", "no ...", "no" alone) -> **no**;
- starts with "evidence of" or with the word "yes" -> **yes**;
- anything else -> **unparsed**, counted and reported (counted wrong in sensitivity and
  specificity, as the pre-registered parser's unparsed answers).

It is fixed here, from the research lead's specification. Its basis is the training split's
answer strings: a CPU step (`scripts/native_answer_patterns.py`, training split only, no model,
no evaluation output) lists the leading-word patterns of the training answers to finding
questions with their counts and the parser's coverage of them, and is committed (phrases and
counts only). If the parser leaves more than 5 % of those training answers unparsed, the list is
reported to the research lead before the readout is used; the parser is not extended silently.

**(b) Where it runs:** on the decoded probe answers saved by `fbr_probe_answers.py`
(`probe_answers_<split>.npz`): on validation for every B2 arm and E2 (FBR cell (i)), and on any arm
and test split whose decoded answers exist or are run with `--split test` / `test_unfiltered`
(the same pass; the non-finite drop list applies). No arm has decoded answers saved yet.

**(c) Reported** next to the pre-registered plain readout and the operating-point readout, per arm,
split and finding (and macro): yes-rate, sensitivity, specificity, balanced accuracy, unparsed
count. Plus a **first-token table** per arm and split: the greedy first answer token as a yes
spelling, a no spelling, "e", or other (the probe-answer pass now saves the first token).

**(d) The E7 question:** E7's first-token table and native readout next to the E5 arms', on
validation.

## FBR

Its cross-entropy targets ("yes" / "no") teach a format E2 never uses. So any change in the
pre-registered plain readout, and in the decoded-answer gate item read with the pre-registered
parser, after FBR is a **format effect** (decision file section 12). The native-format readout is
the relevant plain check; the primary gate quantity (the cross-fitted rare-finding sensitivity,
ranking-based) is unaffected. The recipe stays locked and unchanged (no FBR training has run).
The gate's decoded-answer item is reported both with the pre-registered parser (as locked) and
with the native parser, the latter labelled exploratory; the gate verdict uses the locked one.

## Addition of 2026-11-29 (research lead): the training check stopped; presence questions; the readout blocked

**What the first check found.** Of 72,351 training answers to finding questions (questions that
name a finding or abnormalities), the parser read 6,364 as yes, 33,512 as no and left 32,475
unparsed (44.9 %), so the check stopped as designed. Most unparsed answers answer other question
types (counts, sizes, colours, text, locations: "abnormalities are" 2,295, "text is" 1,897, "polyp
measures" 831); some look like affirmative presence answers ("one polyp" 1,512, "one abnormal"
1,300, "a single" 960, "there is" 686, "polyps remain" 598). The denominator was too wide.

**The presence set (fixed here, before its result is seen; `native_readout.presence_question`).**
A training question is a presence question when, in this order, it (1) names polyp, oesophagitis
(either spelling: `o?esophagitis`) or ulcerative colitis; (2) is a yes/no question (starts with is,
are, was, were, does, do, did, can, could, has, have, would, will, should); (3) asks about presence
("is/are there", any, present, presence, visible, evidence, see/seen/show(s/n), contain(s),
detect..., identif..., observ..., note(d)); (4) is not about removal (remov..., resect...,
excis...: "have all polyps been removed" is answered "no" when polyps remain, the opposite
polarity); (5) has one part (Kvasir-VQA-x1 `complexity` 1, so the answer's start answers this
question). The check prints how many questions each condition removes, the count per finding (a
zero would show a missed spelling) and the question classes. One-part yes/no presence questions
about abnormalities in general are a separate stratum, reported beside it, never mixed in. Fewer
than 200 presence answers stop the check; no other set is used instead.

**The candidate parser (`parse_native_candidate`; the recorded parser is unchanged until the
rerun).** From the research lead's list of training patterns only (no validation or test answer):
negatives first ("no ...", "none / nothing / neither", "there is/are no ...", "not / absent /
absence of / without ..."), the recorded affirmatives ("evidence of", "yes"), then affirmatives of
the list, only when the first clause holds no negation word (otherwise unparsed, never "no"): a
count or quantifier (one, a single, single, two-five, several, multiple, some, many, a few,
numerous, residual, a/an) within four words of a finding noun (polyp(s), lesion(s),
abnormality/ies, finding(s), area(s), region(s), growth(s), mass(es), ulcer(s), ulceration(s),
inflammation, oesophagitis, colitis); a finding noun followed within three words by is, are,
remain(s), present, visible, seen, evident, identified, detected, observed, noted, appear(s),
shown ("polyps remain", "oesophagitis is present"); "there is/are ..."; "(the image) shows /
contains / displays / reveals / demonstrates ..."; "present / visible / seen / detected /
identified / positive ...". The check counts each rule's matches on the presence set and prints
the four-word patterns of what stays unparsed.

**The rule.** If the candidate leaves at most 5 % of the presence answers unparsed, its rules with
matches become the final parser, recorded in a further dated addition before the readout is
computed on any evaluation output (FBR cell (i)'s answers included); above 5 %, the remaining
patterns go to the research lead. **Until then the readout is not computed** (`PARSER_RECORDED`
is unset: the exploratory analysis writes the first-token table only, and the FBR pilot's
reported-only native item is left out).

## Addition of 2026-11-29 (research lead): E7 and E7U answer yes / no directly (validation, exploratory)

FBR cell (i) (account 3; dataset `fbr-probe-answers-acc3`; counts as the research lead reported
them from the cell's log, which is not in the repository) decoded the 681 validation probes of 8
models. Answers the **pre-registered** parser (`clinical.parse_yes_no`) leaves unparsed, of 681:

| Model | E2 | E5 magnitude | E5 activation | E5 Taylor | E6 | E5R | E7 | E7U |
|---|---|---|---|---|---|---|---|---|
| Unparsed | 415 | 501 | 423 | 364 | 296 | 469 | **0** | **0** |

E7 and E7U (E7's scores with E5's allocation) are the only models that answer in the yes/no
format on every probe; E2 and the generic arms mostly answer in the dataset's descriptive style.
**The research lead's reading (a hypothesis, not tested here):** E7's criterion scores a unit by
its removal's signed effect on the log-probability of the yes/no answer on the probe template,
so it removes units whose removal raises that log-probability, which selects for the yes/no
format; this could explain E7's plain-answer advantage and much of its calibration advantage as a
format effect. E7U sharing it points to the scores, not to E7's global allocation. Exploratory,
validation split only; no verdict changes. For the discussion: **a pruning criterion defined on a
probe's readout can change the model's answer format.** The first-token table and, once the
parser is recorded, the native readout list E7 and E7U next to the E5 arms (`READOUT_ORDER`).


## Addition of 2026-12-02 (research lead; recorded 2026-12-03): the final parser

Recorded **before** the readout is computed on any evaluation output (FBR cell (i)'s answers
included).

**The check passed.** RC-EX1 cell (3f) (account with `medcompress-data`, commit 4038a6bb of the
shared data; training answers only): 106,627 training questions, 4,531 kept as presence
questions (removed in order: names a finding 59,508; yes/no form 21,908; presence wording 968;
not about removal 6,821; single part 12,891). On those answers the initial parser (2026-11-25)
read yes 64, no 4,311, unparsed 156; the candidate yes 202, no 4,311, unparsed 18: **0.4 %, at or
below 5 %.** Candidate rules with matches: `no_word` 4,311, `evidence_or_yes` 64, `count_noun`
122, `noun_present` 16; the other six (`none`, `there_is_no`, `not_absent`, `there_is`,
`image_shows`, `present_word`) matched nothing. The 18 left unparsed: "polyps not completely
excised" 10, "polyps remaining in the" 4, "incomplete polyp removal noted" 2, "polyps remaining in
colonic" 1, "incomplete removal of polyp" 1.

**The generic presence set** (one-part yes/no presence questions about abnormalities in general,
reported beside it, never mixed in): 3,962 answers; the candidate read yes 2,137, no 1,774,
unparsed 51 (1.3 %). "evidence of" 1,940 -> yes; "no significant" 1,713 -> no. Of the 51 unparsed,
50 begin "presence of ..." ("presence of colonic polyp" 26, "presence of a colonic" 19, "presence
of a single" 2, "presence of a small" 2, "presence of a benign" 1), all affirmative; the other is
"inflammation of the esophagus" (1).

**The final parser** (`native_readout.parse_native`, `FINAL_RULES`), on the lower-cased answer with
leading non-letters dropped, in this order:

1. `no_word`: starts with the word "no" -> **no**;
2. `evidence_or_yes`: starts with "evidence of" or the word "yes" -> **yes**;
3. `count_noun`: a count or quantifier within four words of a finding noun -> **yes**;
4. `noun_present`: a finding noun followed within three words by a presence word -> **yes**;
5. **`presence_of`** (added here): starts with "presence of" -> **yes**;
6. anything else -> unparsed (counted, wrong for positives and negatives).

Rules 3-5 apply only when the first clause (up to the first . , ;) holds no negation word;
otherwise the answer is unparsed, never "no" (negation checked first, as built). `presence_of`
comes from training answers only (the 50 generic presence answers above), is decided before any
readout, and is the only unparsed pattern with more than 2 answers there. The six rules without a
match are dropped, as the rule of 2026-11-29 said ("its rules with matches"); dropping a rule
that never decided an answer changes no reading.

**Coverage with the final parser (training).** Presence set: unchanged from the candidate,
unparsed 18 of 4,531 (0.4 %); `presence_of` matches none of them. Generic presence set: expected
unparsed 1 of 3,962 (0.03 %; yes 2,187, no 1,774) if none of the 50 "presence of" answers holds a
negation word in its first clause (the check printed their first four words only); at most 51
(1.3 %). The rerun of cell (3f) prints the final parser's exact coverage and rule matches for both
sets (`FINAL PARSER (addition of 2026-12-02): ...`); they are added here when it is committed.

**Limitation.** The presence selection kept **polyp questions only** (per finding: polyp 4,531;
oesophagitis 0; ulcerative colitis 0; the question classes: polyp removal status 2,098, polyp
count 1,269, polyp size 1,164). The training data hold no one-part yes/no presence questions about
the two rare findings. So for oesophagitis and ulcerative colitis the parser's coverage rests on
the generic presence answers ("evidence of ..." / "no significant ..."), which is consistent with
E2's decoded answers ("evidence of ulcerative colitis", "No evidence of oesophagitis"; section
"What FBR cell (ii) showed"). Both sets' coverage is reported side by side wherever the parser's
coverage is cited.

**The readout is unblocked** (`PARSER_RECORDED = "2026-12-02"`). First use: FBR cell (i)'s
validation answers (dataset `fbr-probe-answers-acc3`; E2, E5 magnitude / activation / Taylor, E6,
E5R, E7, E7U), per finding and arm: yes-rate, sensitivity, specificity, balanced accuracy and
unparsed count, next to the pre-registered plain and operating-point readouts (RC-EX1 cell (3g)).
The FBR pilot's reported-only native item (`decoded_macro_ba_native`) uses the same parser; the
gate verdict still uses the locked parser. Exploratory; validation only; no verdict changes.
