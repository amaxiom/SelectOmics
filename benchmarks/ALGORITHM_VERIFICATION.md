# Do the published findings hold under the other classifiers?

Every figure this package published came from XGBoost, which is the default. A
finding that is really a property of gradient boosted trees would have been
indistinguishable from a property of the method, so the evidence was re-run
under random forests, logistic regression and support vector machines.

Three bodies of evidence, in the order they were checked:

| Sections | What was re-run | Scale |
|---|---|---|
| 1 to 6 | The consensus rule harnesses | 5 seeds x 2 scenarios x 4 algorithms |
| 7 | Two real microRNA layers, for the examples' claims | 1 seed x 2 layers x 4 algorithms |
| 8 | The headline benchmark and its comparators | 5 seeds x 13 scenarios x 4 algorithms |

Reproduce the consensus sections with:

```
python consensus_rule_sweep.py --tier synthetic --algorithm RF
python consensus_rule_sweep.py --tier synthetic_interaction --algorithm RF
```

and the same for `LR` and `SVM`, then `python consensus_rule_report.py`.

Section 7 is `python algorithm_cohort_probe.py`. Section 8 is

```
python benchmark_synthetic.py --full --thorough --seeds 5 --algorithm RF --output results_full_5seed_rf
```

and the same for `LR` and `SVM`, then `python algorithm_benchmark_report.py`.
The XGBoost arm is the already-published `results_full_5seed`, not re-run.
Section 8.4 is a further run and its own report script; both are given there.

## 1. What held everywhere

**The keep and drop framings are the same set.** `consensus_rule_sweep.py`
asserts this per rung as it runs. It is a tautology (`votes_keep + votes_drop =
n`), and it now has 200 assertions behind it across 10 tiers rather than 100
across 5, none of which fired.

**The pooled rules are degenerate.** The binary search for a retention
percentile settles at 0.0 on every tier, so the pooled rule collapses exactly
onto the one-vote intersection rung. Checked set by set: `pool_int` is
identical to `keep_int` at one vote on all 10 tiers, all 5 seeds. This was
already recorded for XGBoost; it is not an XGBoost artefact.

**Recall survives the landing.** On every tier where the landing moved, recall
was unchanged or changed by at most 0.040. What a looser rung buys is false
positives, not missed signal, under all four algorithms.

## 2. What the default delivers, per algorithm

The panel each algorithm actually ships at the shipped defaults
(`min_features_floor=15`, `min_consensus=0.4`, 5 consensus models), scored
against the planted truth and averaged over 5 seeds. Kuncheva is across seeds.

| Algorithm | Additive: n, precision, recall, F1, K | Interaction: n, precision, recall, F1, K |
|---|---|---|
| XGBoost (default) | 10.0, 1.000, 1.000, **1.000**, 1.000 | 12.8, 0.799, 1.000, **0.884**, 0.803 |
| Random forest | 12.6, 0.845, 1.000, 0.905, 0.817 | 25.6, 0.385, 0.980, 0.552, 0.403 |
| Logistic regression | 7.2, 0.932, 0.640, 0.691, 0.468 | 5.4, 1.000, 0.540, 0.698, 0.703 |
| Support vector machine | 16.6, 0.326, 0.540, 0.405, 0.571 | 14.2, 0.575, 0.800, 0.666, 0.653 |

XGBoost is the best of the four on both scenarios by F1 and by cross-seed
agreement, which is a reason to keep it as the default that did not exist
before this was measured. The two linear models fail in opposite directions:
logistic regression is precise and misses roughly half the planted features
(recall 0.640 and 0.540), while the support vector machine on additive signal
keeps three features in ten that are not signal at all.

These are two synthetic generators with 10 informative features among 2000, so
the ranking is a result about this signal shape and not a general claim.

## 3. The feature floor fix changes a default run under RF and SVM

The `relax_consensus_intersection` floor fix was measured as changing nothing
at the shipped defaults. That is true, and only true, of XGBoost. Scoring the
rule as it was against the rule as it is, over the same recorded panels, both
under the shipped `min_consensus`:

| Tier | Rungs before | Rungs after | n | precision | F1 | Kuncheva |
|---|---|---|---|---|---|---|
| synthetic_rf | 4,4,4,4,4 | 5,5,4,5,5 | 25.6 to 12.6 | 0.399 to **0.845** | 0.568 to 0.905 | 0.453 to 0.817 |
| synthetic_interaction_svm | 4,3,3,3,3 | 4,4,4,3,4 | 18.6 to 14.2 | 0.457 to **0.575** | 0.590 to 0.666 | 0.631 to 0.653 |

Recall is unchanged at 1.000 on the first and falls 0.040 on the second. The
other eight tiers are byte-identical before and after.

The mechanism is rung spacing. XGBoost and logistic regression produce rungs so
sparse that `min_consensus` always stops the descent before a gap is reached.
Random forests produce dense rungs (11, 26, 93, 272, 491 on the additive
scenario) where a floor of 15 falls squarely in the gap between 11 and 26, so
the floor binds and the overshoot is real. This is the case the fix was written
for, and it took a second algorithm to produce it.

## 4. The union rung is degenerate under LR and SVM

Under both linear models the union ladder is **flat**: the same panel at every
rung from unanimity down to one vote.

| Tier | Union panel at rungs 5, 4, 3, 2, 1 |
|---|---|
| synthetic_lr | 582, 582, 582, 582, 582 of 2000 |
| synthetic_interaction_lr | 639, 639, 639, 639, 639 of 2000 |
| synthetic_svm | 582, 582, 582, 582, 582 of 2000 |
| synthetic_interaction_svm | 639, 639, 639, 639, 639 of 2000 |

The union rung asks for `r` replicate votes in **at least one** stage. When a
stage is not selective it votes unanimously for everything it was given, and
that stage alone satisfies the union at every level. An L1 stage whose
regularisation zeroes every coefficient leaves
`SelectFromModel(threshold='mean')` with a zero threshold that every feature
clears, which is exactly this. The intersection requires both stages and is
therefore immune.

Two consequences.

**`allow_union_rung=True` is dangerous under these two algorithms.** Asked
directly, with everything else at its default:

| Tier | `allow_union_rung=False` | `allow_union_rung=True` |
|---|---|---|
| synthetic_lr | 3 features, `consensus_limited` | **582 features**, `union` |
| synthetic_interaction_lr | 6 features, `consensus_limited` | **639 features**, `union` |

Under XGBoost, random forests and both real cohorts the flag changes nothing or
close to it, because there the intersection reaches its floor first.

**The agreement label was wrong, and is fixed.** Those 582 and 639 feature
panels were reported at an agreement of 1.00 and labelled `unanimous`, because
`agreement_label` read the fraction off the same bands it uses for the
intersection. For a union rung that fraction is replicate agreement inside
whichever single stage satisfied it, and says nothing about whether the stages
agreed with each other. `agreement_label` now returns **`within one stage
only`** for a union rung, the same way it already overrode the bands for
`rank_average`. The panel is still returned, since a caller who set the flag
asked for it, but it is no longer described with a word that invites the
opposite reading.

The flag is off by default, so no default run was affected.

## 5. The polarity comparison is not available under LR or SVM

The size-matched comparison of the two stage rules, which is the substance of
`CONSENSUS_RULE_POLARITY.md`, pairs each union rung with the intersection rung
nearest it in panel size. Under logistic regression and support vector machines
there is no such pair to form at any tolerance: with the union ladder flat at
582 or 639 and the intersection ladder running from 0.2 to 45.8, the nearest
intersection rung is between 86% and 99% away from every union rung.

| Tier | Nearest intersection rung, as a fraction of the union panel |
|---|---|
| synthetic | 0.00, 0.02, 0.04, 0.03, 0.84 |
| synthetic_interaction | 0.02, 0.04, 0.24, 0.11, 0.78 |
| synthetic_rf | 0.21, 0.18, 0.05, 0.16, 0.18 |
| synthetic_interaction_rf | 0.18, 0.03, 0.03, 0.03, 0.03 |
| synthetic_lr | 0.97 at every rung |
| synthetic_interaction_lr | 0.99 at every rung |
| synthetic_svm | 0.92 at every rung |
| synthetic_interaction_svm | 0.86 at every rung |

So the polarity result holds on XGBoost and random forests and is **untestable**
under the two linear models, not refuted by them. That is a limit on the
original finding, and it is a limit of the comparison rather than of the rule:
where the union ladder carries no agreement information there is nothing to
compare it against.

## 6. A crash the verification found

`_agreement` in `seed_stability.py` computed the overlap coefficient as
`len(a & b) / min(len(a), len(b))` with no guard on an empty panel. Under
logistic regression the intersection at unanimity is empty on four of five
seeds of the additive scenario, and the report raised `ZeroDivisionError` on
the first non-XGBoost tier it reached.

An empty panel is a real outcome, not a missing one, and it makes some of these
indices undefined rather than zero: a rule that returned nothing has not
disagreed with the other seeds, there is simply no answer to compare. The
undefined pairs are now dropped from each mean and counted, so an agreement
figure is never averaged against a pair that had no agreement to measure. The
two indices have different domains and are counted separately, since Jaccard
needs only one non-empty panel (disjoint sets legitimately score 0) while the
overlap coefficient needs both. `core_fraction_of_mean_panel` had the same
division and is now `None` when every panel is empty.

`kuncheva_stability` already handled this correctly, returning nan with the
reason logged.

## 7. On real data the Step 3 gate is set by the algorithm, not the layer

`algorithm_cohort_probe.py`, two real microRNA layers, seed 1, all four
algorithms. Step 2's output is what the Step 3 gate of 30 reads, so this is the
quantity that decides whether the most expensive step runs at all.

| layer | algo | step 1 | step 2 | step 3 | panel | Step 3 | wall s |
|---|---|---|---|---|---|---|---|
| GBM miRNA | XGB | 153 | 113 | 10 | 10 | ran | 492 |
| GBM miRNA | RF | 153 | 150 | 13 | 13 | ran | 291 |
| GBM miRNA | LR | 153 | 23 | 23 | 23 | gated | 26 |
| GBM miRNA | SVM | 153 | 10 | 10 | 153 | gated | 19 |
| OV miRNA | XGB | 126 | 110 | 8 | 110 | ran | 342 |
| OV miRNA | RF | 126 | 126 | 16 | 16 | ran | 315 |
| OV miRNA | LR | 126 | 21 | 21 | 21 | gated | 28 |
| OV miRNA | SVM | 126 | 14 | 14 | 126 | gated | 22 |

**The gate fires on the algorithm.** On identical data, Step 2 returns 113 and
110 features under XGBoost and 150 and 126 under random forests, all of which
clear the gate, against 23 and 21 under logistic regression and 10 and 14 under
a support vector machine, none of which do. Nothing about the layer changed.

**The user guide's count is correct, and correct for the wrong stated reason.**
`docs/USER_GUIDE.md` says Step 3 skips in seven of the ten per-layer notebooks.
Read off the `pipeline_summary.csv` of each recorded run, that is exact: GBM
CNV 16, GBM Methy 19, GBM mRNA 18, GBM merged 25, OV Methy 29, OV mRNA 20 and
OV merged 15 are all below 30, while GBM miRNA 110, OV CNV 70 and OV miRNA 115
are above it. OV Methy at 29 is the near-miss the guide points to. But the
three that run are exactly the three this probe shows becoming gated under the
linear models, so the count is a property of the default classifier. Under
logistic regression or a support vector machine it would move toward ten of
ten. The claim does not reverse, it gets stronger, and the guide should say
which classifier it is counting.

**Runtime follows Step 3, and that claim is algorithm-robust.** Where Step 3
ran, 291 to 492 seconds; where it was gated, 19 to 28. A factor of 10 to 20 on
the same data, in every case decided by Step 2's output size rather than by the
width of the input.

### 7.1 Under a support vector machine Step 2 collapses, and the recommendation catches it

The `panel` column above is the finding worth acting on. Under a support vector
machine both layers deliver Step 1's entire output, 153 and 126 features, even
though Step 2 narrowed them to 10 and 14. That is not the recommendation
misfiring. It is the validation table it chose on:

| GBM miRNA, SVM | n features | cv AUC | cv sd | bootstrap | LOO |
|---|---|---|---|---|---|
| Step 0 (Reference) | 286 | 0.846 | 0.072 | 0.848 | 0.853 |
| Step 1 (Data Cleaning) | 153 | 0.838 | 0.071 | 0.850 | 0.839 |
| Step 2 (Regularization) | 10 | 0.523 | 0.138 | 0.609 | 0.530 |
| Step 3 (Wrappers) | 10 | 0.523 | 0.138 | 0.609 | 0.530 |

Step 2's ten features score 0.523, which is chance. The one-standard-error rule
prefers the smallest panel inside the band of the best, and 0.523 is nowhere
near the band, so the panel was refused and the run fell back to Step 1. On OV
miRNA the same thing happens less violently, 14 features at 0.821 against 126
at 0.913.

Two things follow. The architecture's fallback works, and this is the clearest
evidence for it in the repository: a step failed outright and nothing
chance-level was shipped. And under a support vector machine on these layers
SelectOmics performs no useful selection, because the panel it delivers is the
one Step 1 handed it. That belongs in the guidance on choosing `algorithm`,
which currently presents the choice as a speed and accuracy trade.

**This also undercuts the Step 3 gate's stated rationale.**
`docs/METHODS_GUIDE.md` justifies the gate by arguing a panel below 30 has
"already been filtered to near-purity", citing Step 2's benchmark precision of
0.970. Under a support vector machine Step 2 returns 10 features at chance
accuracy, and under random forests it returns 16.7 features at precision
0.841 on the two synthetic scenarios the single-step ablation arms cover. In
both the panel is narrow and impure at once, which is the case the rationale
assumes away. The gate's behaviour is defensible; its
justification is XGBoost-specific.

## 8. The headline benchmark under all four classifiers

Every figure in `BENCHMARKS.md` section 2 came from XGBoost, so a property of
gradient-boosted trees was indistinguishable from a property of the method.
`benchmark_synthetic.py` now takes `--algorithm`, and the same 13 scenarios at
the same 5 seeds were run under all four. The comparator rows do not move:
LASSO, ElasticNet, RFECV, SHAP and the rest build their own estimators and
never read `config.algorithm`, so they are a fixed baseline and only the
SelectOmics arms shift.

| Method | F1 | sd | Precision | Recall | Kuncheva | n sel | s/trial |
|---|---|---|---|---|---|---|---|
| SelectOmics XGB | 0.810 | 0.149 | 0.973 | 0.731 | 0.694 | 9.3 | 111.7 |
| SelectOmics RF | 0.808 | 0.150 | 0.760 | 0.933 | 0.672 | 14.6 | 378.0 |
| SelectOmics LR | 0.747 | 0.176 | 0.859 | 0.749 | 0.587 | 10.7 | 160.9 |
| SelectOmics SVM | 0.522 | 0.238 | 0.614 | 0.499 | 0.323 | 9.7 | 100.5 |
| SHAP | 0.604 | 0.225 | 0.587 | 0.812 | 0.421 | 31.0 | 0.7 |
| LASSO | 0.549 | 0.281 | 0.510 | 0.898 | 0.415 | 41.3 | 3.7 |
| RFECV | 0.402 | 0.206 | 0.447 | 0.719 | 0.448 | 39.6 | 10.9 |
| ElasticNet | 0.342 | 0.350 | 0.280 | 1.000 | 0.276 | 127.5 | 3.3 |
| RF_Importance | 0.212 | 0.356 | 0.191 | 0.988 | 0.184 | 434.6 | 0.4 |
| PermImportance | 0.181 | 0.142 | 0.792 | 0.107 | 0.129 | 1.2 | 18.4 |
| VarCorr_Baseline | 0.070 | 0.120 | 0.041 | 0.758 | 0.015 | 1540.7 | 0.9 |

`null_control` is excluded, having no true positives to score. Note that the
0.810 here and the 0.804 in `BENCHMARKS.md` section 2.1 are not in conflict:
that figure averages 10 development scenarios and this one averages 12.

**These means pool both splits, and `BENCHMARKS.md` does not.** The scenario
set is partitioned once: `adversarial_large_n` and `omics_ultra_sparse` are the
holdout, the other ten informative scenarios are development, and each scenario
belongs to one split for every arm and seed. `BENCHMARKS.md` reports the
development split, which is why its headline reads 0.804 where the pooled mean
over all twelve reads 0.810. The two are the same run, not a disagreement.
Every conclusion in this section survives the restriction:

| Algorithm | pooled, 12 | development, 10 | holdout, 2 |
|---|---|---|---|
| XGB | 0.810 | 0.804 | 0.842 |
| RF | 0.808 | 0.830 | 0.699 |
| LR | 0.747 | 0.749 | 0.738 |
| SVM | 0.522 | 0.508 | 0.593 |

The best comparator is SHAP either way, at 0.604 pooled and 0.577 on
development, so the three classifiers that beat it still beat it and the
support vector machine still loses to it, by more on development than pooled.
The holdout column is two scenarios and should not be read as an estimate.

### 8.1 What held

**The headline result survives for three of the four.** XGBoost, random forests
and logistic regression all clear every comparator, the worst of them (LR at
0.747) still well above SHAP at 0.604.

**The LASSO and ElasticNet verdicts do not reverse.** Scenarios won of 12:

| rival | XGB | RF | LR | SVM |
|---|---|---|---|---|
| LASSO | 8 | 11 | 8 | 5 |
| ElasticNet | 9 | 10 | 9 | 8 |
| SHAP | 9 | 11 | 9 | 3 |

The losses cluster on the same scenarios under every classifier, namely
`adversarial_easy`, `adversarial_large_n` and `omics_tiny_n`. Against each
scenario's best rival, random forests win 10 of 12 against XGBoost's 7.

### 8.2 What did not hold

**Precision is not the shape of the win; it is the shape of the XGBoost win.**
0.973 under XGBoost, 0.760 under random forests, 0.859 under logistic
regression, 0.614 under a support vector machine. On the development split
alone, which is what the published 0.970 figure is, those read 0.970, 0.748,
0.858 and 0.572, so the published claim reproduces exactly on its own split and
the contrast is sharper there, not weaker. Under random forests the
error profile inverts: recall rises to 0.933 and the panel widens to 14.6,
reaching the same F1 by the opposite route. This claim was carried verbatim in
`README.md`, the user guide front matter and twice in `BENCHMARKS.md`, in one
place as the thing the entire advantage rests on. All four now name the
classifier.

**A support vector machine is not a usable setting.** F1 0.522 is below SHAP
(0.604) and below LASSO (0.549), so the pipeline is beaten by the methods it
exists to improve on, and it wins only 2 scenarios of 12 against each
scenario's best rival. Stability is 0.323 against XGBoost's 0.694. It is the
most conservative arm on `null_control`, at 2.6 false positives against
XGBoost's 5.8, but that conservatism is the same mechanism: recall 0.499 says
it is discarding signal rather than noise. Section 7 shows the same failure on
real data, where Step 2 hands over a chance-level panel. The user guide's
`algorithm` row now says so.

**Two robustness figures degrade in step with each other.** False positives on
`null_control`: 5.8, 12.0, 15.8, 2.6 for XGB, RF, LR, SVM. Kuncheva stability:
0.694, 0.672, 0.587, 0.323. Only the SVM column breaks the pattern, and for the
reason just given.

**Runtime is not comparable across classifiers.** 378.0 s/trial under random
forests against 111.7 under XGBoost, a factor of 3.4 for the same work.

### 8.3 The per-step arms, read correctly

The single-step ablation arms run on only 2 of the 13 scenarios, because
ablating a step is only informative where the step has something to ablate.
Averaging those against the full pipeline's 12-scenario mean compares different
problems, and the 2 they cover happen to be among the hardest, which flatters
them by several tenths. Restricted to the scenarios all five arms share:

| Algorithm | pipeline | S1 to 2 | S1 only | S2 only | S3 only |
|---|---|---|---|---|---|
| XGB | 0.611 | 0.611 | 0.160 | 0.613 | 0.413 |
| RF | 0.883 | 0.883 | 0.160 | 0.882 | 0.883 |
| LR | 0.648 | 0.648 | 0.160 | 0.702 | **0.937** |
| SVM | 0.560 | 0.560 | 0.160 | 0.550 | 0.457 |

Under logistic regression Step 3 alone appears to beat the composed pipeline
by 0.29. That is 10 trials on `adversarial_easy` and `omics_tiny_n`, so it was
flagged as a lead to follow rather than a conclusion. Section 8.4 runs it on
the full scenario set and the lead does not survive at that size.

### 8.4 Step 3 alone on the full scenario set, algorithm=LR

The arm was re-run on all 13 scenarios at 5 seeds, with the comparators skipped
because they never read `config.algorithm`:

```
benchmark_synthetic.py --full --thorough --seeds 5 --algorithm LR \
    --skip-comparators --ablation-everywhere SO_S3_only \
    --output results_s3_full_lr
```

Every figure in this section comes from `python s3_full_scenario_report.py`,
which reads that directory against `results_full_5seed_lr` and refuses to
report at all if the two disagree on a repeated arm.

Two checks before reading it. The run repeats `SelectOmics` and `SO_S1->2`,
which `results_full_5seed_lr` already holds at the same settings and seeds, and
both reproduced to 0.0000 on all 12 scenarios, so the new flags did not perturb
anything. And Step 3 ran genuinely in all 60 trials: no `steps_skipped` value
is set on any of them, so none is a gated pass-through.

The 0.29 lead becomes 0.066:

| | pipeline | S3 only | delta |
|---|---|---|---|
| Mean F1, 12 scenarios | 0.747 | 0.814 | +0.066 |
| Scenarios won | 4 | 8 | |

A mean of 0.066 over arms that differ by 0.8 in places is not the result, and
it does not rest on the split: on the ten development scenarios it is +0.078
with Step 3 alone winning 7 of 10, and on the two holdout scenarios +0.004 with
one win and one loss, because the largest win and the largest loss both fall
there. What the mean hides is dimensionality:

| Regime | scenarios | pipeline | S3 only | delta | S3 wins |
|---|---|---|---|---|---|
| n/p >= 0.1 | 6 | 0.747 | 0.953 | +0.205 | 6 of 6 |
| n/p < 0.1 | 6 | 0.747 | 0.674 | -0.073 | 2 of 6 |

The two largest wins are `adversarial_easy` (+0.363) and `adversarial_large_n`
(+0.328), where n/p is 2.5 and 2.7 and within-block correlation is 0.10. Those
are the two scenarios the generator labels the LASSO regime, and they are not
omics. The two largest losses are `omics_high_dim` (-0.447, p=5000, rho=0.80)
and `omics_ultra_sparse` (-0.320, p=10000, rho=0.75), which are the regime the
package exists for. So Step 3 alone wins where the raw matrix is already well
conditioned for a linear model and the filter steps are discarding signal, and
loses where p greatly exceeds n.

**It is also buying that F1 with precision.** Averaged over the 12 scenarios:

| arm | precision | recall | n selected | false positives on `null_control` |
|---|---|---|---|---|
| pipeline | 0.859 | 0.749 | 10.7 | 15.8 |
| S3 only | 0.731 | 1.000 | 20.1 | 24.2 |

Step 3 alone returns roughly twice the panel, and on `null_control`, where
there is no signal at all and every selection is a false positive, it returns
53% more of them. For a method whose stated purpose is a short, defensible
panel, that is the wrong trade even where the F1 is higher.

**Read the recall of 1.000 with care.** It is exactly 1.000 in 60 of 60 trials,
which is a property of the scenario design as much as of the method: ground
truth is the single lead feature of each informative correlated block, so any
method that keeps a superset spanning every block scores perfect recall. In
`omics_high_dim` the arm reached recall 1.000 while selecting up to 122
features for 5 informative ones. The number that distinguishes the arms on this
design is precision, not recall.

**Verdict on the gate.** This does not support lowering
`MIN_FEATURES_FOR_RFECV` for linear models. Within the omics regime the gate
turns off a step that would have cost 0.073 of F1 and nearly doubled the panel.
The section 7 finding stands on its own terms and is unchanged: under LR and
SVM the gate fires on real cohort layers because Step 2 returns too few
features, and that is the gate behaving as designed.

## 9. What this does not cover

- The synthetic arms use two generators, and the real-data arm in section 7 is
  two microRNA layers at one seed. Those are the two narrowest layers in the
  examples, chosen because they are the cheap ones; a wide layer such as OV CNV
  may gate differently and was not run.
- Section 7 reads one seed per cell. The step sizes there are far apart enough
  that seed noise cannot move a 10 across a gate of 30, but the wall-clock
  column is a single observation and was taken while the benchmark matrix was
  running, so it shows the ratio, not a clean timing.
- Step 2 only, as with the rest of this harness. Step 3 uses the same ladder
  and is not measured here, so the claim in section 3 that eight tiers are
  unchanged is a claim about Step 2.
- Default hyperparameters for each algorithm. A tuned support vector machine
  might not keep three non-signal features in ten.
- The real-data comparison against LASSO, elastic net, SHAP and the rest is
  the default classifier only. `benchmark_lgg.py` takes no `--algorithm`, so
  every figure in section 5 of `BENCHMARKS.md` is `"XGB"`, and section 7 here,
  which does run all four on real cohorts, carries no comparators. Re-running
  that head-to-head under the other three would cost roughly what the synthetic
  matrix cost and has not been done.
- Section 8 is synthetic only, 5 seeds. Its single-step rows rest on 2
  scenarios except `SO_S3_only` under LR, which section 8.4 runs on all of
  them; the other arms and the other three algorithms have not been widened.
  The real-data arm is section 7.
- Section 8.4 is one algorithm and one isolated arm. Whether `SO_S1_only` and
  `SO_S2_only` show the same dimensionality split, and whether `SO_S3_only`
  does under XGB, RF or SVM, is not measured.
- 5 seeds, so the intervals are wide. The effects in section 3 are much larger
  than the spread; the ranking in section 2 should not be read as separating
  the middle two algorithms.
