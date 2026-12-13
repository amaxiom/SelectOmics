# Pre-registration addendum: is the step choice ranked on the wrong samples?

**Written 2026-10-08, before any holdout-ranking run on these cohorts existed.**
Extends `PREREGISTRATION_SEED_STABILITY.md`; its protocol, tiers and metrics are
adopted unchanged.

## 1. What prompted this

The step-choice rule keeps every panel whose composite score is within one
standard error of the best and takes the smallest. Two attempts to stabilise it
failed, and both failures point at the same place.

- Nine tolerance estimators were replayed on the recorded comparison tables.
  Every one either reproduced the same step switches or broke a cohort that had
  been stable. The tolerance is not the defect.
- A fixed budget (`parsimony_auc_budget`, 0.065) removed every switch, and cost
  0.0168 mean held-out AUC on GBM miRNA and 0.0599 on OV miRNA, up to 0.1217 on
  a single seed. It also *lowered* content agreement, overlap coefficient 0.917
  to 0.864 on GBM and 0.869 to 0.557 on OV. A fixed budget is not the defect
  either.

What the second experiment exposed is a bias. On OV the composite score put the
short panel 0.033 to 0.061 below the best; on held-out data it was 0.081 to
0.122 below, two to three times worse. Every panel is scored on the samples its
own features were selected from, so the score flatters the most aggressively
selected panel. `validation.py` says so in a comment at the point the ranking is
chosen. A rule cannot be repaired while its input is biased toward the option it
is choosing between.

`enable_holdout_ranking` already addresses exactly this: it ranks the steps on
folds held out of the training split. It is off by default on measured grounds,
recorded in `BENCHMARKS.md` section 8: across seven datasets it agreed with the
default on four and changed three choices, each for the worse on ground truth.
**Those seven datasets are synthetic, where Steps 1 and 2 leave a mean of 8
features and Step 3 never runs.** The decision it was rejected on is therefore
not the decision that is failing here.

## 2. Protocol

GBM miRNA and OV miRNA, Arm A of the parent protocol, five seeds 1 to 5, same
settings, with `enable_holdout_ranking=True` and `holdout_ranking_splits` at its
default of 5. Results are written to their own arm, `*_armA_holdout`, so the
published arm is untouched. Compared against the recorded derived-band arm and
the budget arm on: which step is chosen per seed, delivered panel size, held-out
test AUC, recurrent fraction, overlap coefficient and Kuncheva index.

Cost is the reason this was not run earlier: holdout ranking re-runs the
selection steps once per fold, so a seed costs roughly six times a normal run.
Five seeds on two cohorts is expected to take several hours.

## 3. Predictions

**H1. Holdout ranking prefers the larger panel where held-out AUC says it
should.** On the three OV seeds where the derived band chose Step 2 (seeds 1, 2
and 5), holdout ranking also chooses Step 2.
*Fails if* it chooses Step 3 on any of them, which would mean ranking on
held-out folds does not recover the advantage those panels demonstrably have.

**H2. It costs no held-out AUC on these cohorts.** Mean test AUC under holdout
ranking is within 0.01 of the derived band on both cohorts, and not below it by
more than that.
*Fails if* mean test AUC drops by more than 0.01 on either cohort, which would
put it in the same category as the budget and close off this direction.

**H3. It does not fix the seed instability.** The number of distinct steps
chosen across five seeds is unchanged on at least one cohort.
*Fails if* holdout ranking delivers one step per cohort on both.

H3 is a prediction of failure, declared because the step switches follow Step 3
returning a differently constituted panel on every seed, and ranking the panels
more honestly does not make Step 3 deterministic. If H1 and H2 hold while H3
also holds, the correct conclusion is that holdout ranking fixes the *bias* and
not the *instability*, and the two should stop being discussed as one problem.

## 4. Reporting commitment

Both cohorts are reported in `BENCHMARKS.md` section 10 whichever way the
predictions fall, and section 8's recommendation against holdout ranking is
revised if it holds here, with the synthetic result left standing beside it
rather than replaced. Raw per-seed panels go to
`results_seed_stability/*_armA_holdout/`. A finding that holdout ranking is
right on real cohorts and wrong on synthetic ones is reported as a limit on the
synthetic benchmark, not as a win.

## 5. Deviations

**One, added after the outcome below was written.** The protocol in section 2
specified GBM and OV miRNA. BRCA miRNA was run afterwards, five seeds, same
settings, `enable_holdout_ranking=True`, written to `brca_mirna_armA_holdout`.

It is a deviation and not a third registered cohort, because the outcome on the
first two was already known when it was launched, and because the outcome
section had already published a prediction about it: that BRCA's short panel
might be the exception, since Step 3 won all five seeds there by 0.0000 to
0.0093 rather than the wider margins seen elsewhere. That prediction was
recorded before the run and it failed, which is the one thing this ordering
still permits it to establish. Anything else drawn from this cohort is
exploratory and is labelled so in section 6.

Both originally specified cohorts ran as specified, five seeds each, on the day
the document was written.

## 6. Outcome

Reported in `BENCHMARKS.md` section 10.7; raw per-seed panels in
`results_seed_stability/gbm_mirna_armA_holdout/` and `ov_mirna_armA_holdout/`.

| | Steps chosen | Sizes | Mean test AUC | Overlap | Kuncheva |
|---|---|---|---|---:|---:|
| GBM, derived band | 3,3,2,3,2 | 8 to 99 | 0.8679 | 0.917 | 0.264 |
| GBM, holdout rank | 2,2,2,2,2 | 93 to 113 | **0.8757 (+0.0078)** | 0.665 | 0.422 |
| OV, derived band | 2,2,3,3,2 | 9 to 116 | 0.8852 | 0.869 | 0.244 |
| OV, holdout rank | 2,2,2,2,2 | 110 to 116 | **0.9093 (+0.0241)** | 0.889 | **0.794** |

**H1, it prefers the larger panel where held-out AUC says it should: HOLDS.** On
all three OV seeds where the derived band chose Step 2, holdout ranking chose
Step 2 as well, and on the two seeds where the band chose Step 3 it corrected to
Step 2, gaining 0.0451 and 0.0753 AUC.

**H2, it costs no held-out AUC: HOLDS, and by a wider margin than predicted.**
It was predicted to cost nothing and it gains, 0.0078 on GBM and 0.0241 on OV.
Of the five runs where it changed the choice, four improved held-out AUC and one
(GBM seed 4) lost 0.0045.

**H3, it does not fix the seed instability: FAILS.** It fixes it. One step on all
five seeds on both cohorts, OV's Kuncheva from 0.244 to 0.794 and its recurrent
set from 14 of 134 features to 107 of 137.

**What that means, and it is not what this document expected.** The bias and the
instability were treated here as two problems, with a prediction that removing
the first would leave the second. They were one problem. The switching came from
a short panel that the training-split score flattered, crossing the eligibility
line on some seeds and not others; scored on samples that did not select it, it
stops being eligible at all and the choice stops moving.

**The cost is the parsimony, and it is the whole of the parsimony.** Panels go
from 8 to 99 features up to 93 to 113 on GBM, and to 110 to 116 on OV. That is
reproducible, more accurate, and not an assay panel. On these two layers the
honest reading is that the short panel was never justified: Step 2's output was
better on 9 of the 10 runs once scored properly, so Step 3's further cut was
removing signal.

**BRCA miRNA, added afterwards as the deviation in section 5 records, and the
prediction about it failed.** This section originally said BRCA might be the
exception, because Step 3 won all five seeds there by 0.0000 to 0.0093 rather
than the wider margins on GBM and OV, so its short panel looked earned. It is
not the exception.

| Arm | Steps | Sizes | Mean test AUC | Recurrent | Overlap | Jaccard | Kuncheva |
|---|---|---|---:|---:|---:|---:|---:|
| derived band | 3,3,3,3,3 | 16 to 19 | 0.9107 | 12/29, 41% | 0.721 | 0.537 | 0.673 |
| held-out folds | 2,2,2,2,2 | 179 to 192 | **0.9347** | 162/243, 67% | 0.823 | 0.679 | 0.447 |

Held-out ranking chose Step 2 on all five seeds and gained 0.0145, 0.0166,
0.0212, 0.0153 and 0.0523 test AUC, mean 0.0240, so it wins on 5 of 5. With GBM
and OV that is **14 of 15 runs** across the three narrow layers, mean 0.0442.

**Seed 4 is the demonstration the first two cohorts could not provide.** There
Step 3's panel topped the training-split table outright, gap 0.0000, so no
tolerance width could have declined it, and on held-out data it lost 0.0212. The
training score put Step 3 between 0.0000 and 0.0093 behind the leader across the
five seeds while the real penalty was 0.0145 to 0.0523, understating it by a
factor of two to fifteen.

**Two honest qualifications.** The reproducibility gain here is largely panel
width: raw agreement rises (overlap 0.721 to 0.823, Jaccard 0.537 to 0.679) but
the chance-corrected Kuncheva index *falls*, 0.673 to 0.447, because 179 to 192
features is 63% to 67% of the 286-feature layer and heavy overlap is close to
unavoidable at that width. OV, where Kuncheva rose to 0.794 on panels of the same
width, is the real content-agreement gain; BRCA's case rests on AUC alone. And
this cohort was run knowing the first two results, so its status is exploratory
except for the failed prediction above.

**What the BRCA run does not touch, now checked rather than argued.** The
last-step panels in this arm are identical to the default arm's on sizes, core,
union, recurrent set and Kuncheva index. The PAM50 and mir-4728 results in
`BENCHMARKS.md` section 10.1 are measured on those panels, so they are
unaffected, as is the marker enrichment in section 5.6, which is measured on the
BRCA merged and mRNA layers where Step 3 self-skips.

**A correction to the paragraph this replaces.** It claimed the untested run
bears on the marker-enrichment argument in section 5.6, on the reasoning that
enrichment is markers per feature selected. That was wrong on both counts.
Section 5.6's enrichment is measured on BRCA merged and BRCA mRNA, wide layers
where Step 2 leaves 19 to 20 features and Step 3 self-skips, so no ranking
choice arises. And the PAM50 and mir-4728 results come from section 10.1, which
compares the last completed step from every seed precisely so that the step
choice cannot affect it. The claim that is conditional on this run is the
delivered panel length on BRCA miRNA, which belongs to the parsimony claim in
section 5.2, not to the clinical-relevance claim.

**Section 8's recommendation against holdout ranking is revised, not reversed.**
Its synthetic evidence stands: on seven synthetic datasets it changed three
choices for the worse. Step 3 fires once in 55 synthetic runs, so that evidence
never covered the decision tested here. The error was generalising it to all
data, the same error made with the seed limitation in section 10.1.
