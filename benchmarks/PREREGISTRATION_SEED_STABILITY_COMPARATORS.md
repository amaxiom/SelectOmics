# Pre-registration addendum: are the comparators seed-stable?

**Written 2026-10-07, before any comparator seed-stability run existed.**
Extends `PREREGISTRATION_SEED_STABILITY.md`, whose protocol, tiers and metrics
are adopted unchanged except where stated.

## 1. The gap this fills

The seed-stability study measured only SelectOmics. It found that changing
`random_seed` on a fixed cohort leaves 8 of 70 features recurrent on BRCA mRNA
and 12 of 29 on BRCA miRNA, and reported that as a limitation of the method. That
reading is only available if the comparators do better. Nothing here has measured
them, so the limitation as stated is not yet earned: it could be a property of
feature selection at n << p rather than of this pipeline.

The published stability figures do not settle it. The synthetic Kuncheva index of
0.719 for SelectOmics against 0.336 for LASSO and 0.131 for elastic net
regenerates the data for each seed, so it measures reproducibility across
cohorts, not across seeds on one cohort. The real-data figures vary the fold.

## 2. Protocol

LASSO and elastic net, exactly as implemented for the published benchmark
(`LASSOSelector` and `ElasticNetSelector` in `benchmark_lgg.py`: multinomial
penalised logistic regression, saga, `C` at the library default,
`SelectFromModel(threshold='mean')`, `random_state=seed`), are run under Arm A of
the parent protocol: for each seed the train/test split is built with that seed
by the same `create_train_test_split` the pipeline uses, and the selector is
fitted on that split's training matrix with the same seed. Split and model
therefore move together, as they do for SelectOmics, and for a given seed both
arms see the identical split.

Five seeds, 1 to 5. Tiers are the parent study's, plus BRCA mRNA which has since
completed: synthetic `omics_standard`, BRCA miRNA, GBM miRNA, OV miRNA, BRCA
mRNA. Metrics are the parent study's, with the overlap coefficient and the
recurrence distribution now computed for every arm.

The comparison of record is the **recurrent fraction**: the share of the distinct
features a method produces across five seeds that appear in at least four of
them. It is used because it is insensitive to panel size, and these methods
return panels one to three orders of magnitude larger than SelectOmics.

## 3. Predictions

**C1. The comparators are more seed-stable than SelectOmics.** On each of the
four cohort layers, LASSO and elastic net each have a higher recurrent fraction
than SelectOmics.
*Fails if* SelectOmics matches or beats either of them on any cohort layer.

C1 is predicted because a convex penalised fit should depend on the solver's
random state far less than a consensus of resampled tree ensembles depends on
its own, and because a larger panel has more room to absorb a perturbation
without changing membership.

**C2. Seed sensitivity is general, not specific to SelectOmics.** Every method's
recurrent fraction on every cohort layer is below 0.90.
*Fails if* any comparator is at or above 0.90 on any cohort layer, which would
mean near-complete seed reproducibility is achievable on this data and
SelectOmics simply does not achieve it.

**C3. The comparators buy stability with noise.** On the synthetic tier, where
ground truth is known, the precision of each comparator's recurrent set is below
the precision of SelectOmics's recurrent set.
*Fails if* a comparator's recurrent set is at least as precise.

C1 and C3 are deliberately opposed: C1 expects the comparators to win on
reproducibility and C3 expects them to lose on content. If both hold, the
limitation reported for SelectOmics is real but narrower than it reads, and the
right statement is that it trades seed reproducibility for precision. If C1
fails, the limitation was overstated and must be corrected.

## 4. Reporting commitment

All five tiers and both comparators are reported in `BENCHMARKS.md` section 10
whichever way the predictions fall, and the SelectOmics limitation in section 11
is rewritten to match. Raw per-seed panels go to
`results_seed_stability/comparators/`. If C1 holds, the finding strengthens an
existing caveat and that is the uninteresting outcome; it is reported with the
same prominence either way.

## 5. Deviations

None. All five tiers ran as specified, on the day the document was written.

## 6. Outcome

Reported in `BENCHMARKS.md` section 10.2; raw per-seed panels in
`results_seed_stability/comparators/`.

**C1, the comparators are more seed-stable than SelectOmics: FAILS.** It required
both comparators to lead on all four cohort layers. On BRCA miRNA SelectOmics
leads both, with a recurrent fraction of 41% against 31% for LASSO and 35% for
elastic net, and it holds the highest Kuncheva index on two of the four cohort
layers, BRCA miRNA and GBM, as well as on synthetic data; elastic net leads it on
OV and BRCA mRNA. It is 3 points behind on GBM, and clearly behind on OV, 12% against 45%
and 58%, and on BRCA mRNA, 11% against 23% and 28%. The prediction was wrong and
the reasoning behind it, that a convex fit should be less seed-sensitive than a
resampled consensus, is not supported.

**C2, seed sensitivity is general: HOLDS.** The highest recurrent fraction
measured anywhere is 58%, elastic net on OV miRNA, which still leaves 57 of its
135 distinct features in fewer than four of five seeds. No method approaches the
0.90 threshold on any cohort layer.

**C3, the comparators buy stability with noise: FAILS for LASSO, holds for
elastic net.** On the synthetic tier LASSO's recurrent set reaches precision
1.000 at recall 1.000, matching SelectOmics's exactly, even though its per-seed
precision is lower, 0.833 to 1.000 against 1.000 on every seed. Intersecting five
seeds removes its false positives completely. Elastic net's recurrent set reaches
0.769, so the prediction holds there only.

**What this changes.** The seed-stability limitation as first written in
`BENCHMARKS.md` section 10.1 and in the preprint read as a fault of this
pipeline. It is not: it is a property of selection at n << p on these cohorts,
and SelectOmics sits inside the same band as the standard alternatives, best on
one layer and worst on two. Both documents are corrected, and the correction is
recorded here rather than made silently.

**What it does not change.** The comparators reach their fractions on 122 to
5 242 distinct features against SelectOmics's 14 to 70. On BRCA mRNA elastic
net's 28% is 1 450 recurrent features and SelectOmics's 11% is 8. A reproducible
long list and a short panel are different products, so this result bounds how the
limitation should be read without disturbing the parsimony findings.
