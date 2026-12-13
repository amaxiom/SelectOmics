# Pre-registration: can reproducibility be bought without paying for it?

**Written 2026-10-22, before any run in this document existed.** Extends
`PREREGISTRATION_SEED_STABILITY.md`; its protocol, tiers and metrics are adopted
unchanged.

## 1. What prompted this

Section 10 reports that changing the random seed replaces much of the panel, and
section 10.2 now shows that half of the comparison with LASSO and elastic net is
not even resolvable on five seeds. Every repair considered so far pays for
reproducibility with something else:

- Keeping only features that recur across seeds raises precision and shortens
  the panel but costs recall, 0.96 down to 0.80 on synthetic data.
- Ranking the steps on held-out folds removes the step-choice instability
  completely and gains AUC, but replaces a 16-feature panel with a 186-feature
  one (section 10.7).
- Demanding more agreement per vote has the same shape as the first option.

One idea was tested and failed before this document was written, and it is
recorded because it would have been the cheapest fix. **Correlated substitution
does not explain the instability.** If seeds picked different members of the
same correlated group, reporting groups would fix the measurement for free. Of
the features present in one seed's panel and absent from another, the median
strongest correlation to anything in the other panel is 0.40 on GBM miRNA, 0.53
on BRCA miRNA and 0.40 on OV miRNA. Counting an r >= 0.90 stand-in as a match
moves agreement by 2.4 points on BRCA, 3.9 on OV and **not at all** on GBM. The
panels genuinely disagree. `proxy_agreement.py` reproduces this.

What remains untried is the distinction between **tightening the filter** and
**reducing the noise**. Every option above tightens: it demands more evidence
before a feature survives, which necessarily discards real features. Averaging
over more replicates does not tighten anything. It estimates the same quantity
more precisely, so in principle it can reduce seed sensitivity at no cost in
recall, precision or panel length.

And there is a specific reason to think this has not been tested. The seed study
ran at settings below the package's own defaults, deliberately, to match the
shipped notebooks:

| Setting | Study used | Package default |
|---|---:|---:|
| `n_consensus_models` | 5 | 10 |
| `quick_tune_iterations` | 10 | 50 |
| `n_bootstrap` | 30 | 100 |

So the reproducibility figures that constitute the harshest criticism in
`BENCHMARKS.md` were measured at half the consensus strength the package ships
with. There is also an internal asymmetry: Step 3's stability selection averages
over 50 subsamples while Step 2's consensus averaged over 5 replicates. Step 2
is the weaker link and is where the delivered panel usually comes from on the
wide layers.

## 2. Protocol

GBM miRNA and OV miRNA, Arm A of the parent protocol, five seeds 1 to 5, all
other settings as `COMMON`. Four new arms, each written to its own directory so
the published arm is untouched:

| Arm | Change | Purpose |
|---|---|---|
| `armA_m10` | `n_consensus_models` 5 to 10 | the package default |
| `armA_m25` | `n_consensus_models` 5 to 25 | past the default, to see the trend |
| `armA_t50` | `quick_tune_iterations` 10 to 50 | the package default |
| `armB` | one split installed into every seed | partitions the variance |

`armB` is diagnostic rather than a candidate fix: it cannot be shipped, because
a user has one dataset and one split. It exists to measure how the instability
divides between the train/test split moving and the replicate models moving,
which decides whether averaging more models can help at all.

Compared on: recurrent fraction, Kuncheva index, mean pairwise Jaccard, overlap
coefficient, delivered panel size, held-out test AUC, and which step was chosen
per seed. Every index is reported with the five-seed interval introduced in
section 10.2, because the point estimates in this comparison are not separable
without it and the whole purpose here is to detect a change.

Cost: `armA_m10` is roughly twice a baseline seed, `armA_m25` roughly five
times, `armA_t50` adds tuning only, `armB` is one times. Several hours in total
across both cohorts.

## 3. Predictions

**V1. More consensus models improves reproducibility.** The recurrent fraction
at `m25` is higher than at the 5-model baseline on both cohorts, and the
Kuncheva index is higher on both.
*Fails if* either cohort is flat or worse at `m25`, which would mean the churn
is not replicate noise and no amount of averaging at this stage will fix it.

**V2. It costs nothing it was not already costing.** Delivered panel size,
precision against the recurrent set, and mean held-out test AUC at `m25` are
each within the five-seed interval of the baseline, and test AUC is not lower by
more than 0.01.
*Fails if* panel size or AUC moves outside that interval, which would make this
another trade rather than a free improvement.

**V3. The improvement is small relative to the problem.** Even at `m25`, the
recurrent fraction stays below 60% on both cohorts, the ceiling no method has
beaten on real data.
*Fails if* either cohort exceeds 60%, which would mean the published
instability was substantially an artefact of under-powered settings and that
section 10 needs restating rather than annotating.

**V4. The split dominates the models.** In `armB`, with the split held fixed,
the recurrent fraction is higher than Arm A on both cohorts by more than the
five-seed interval.
*Fails if* `armB` is within the interval of Arm A, which would mean the
replicate models alone generate most of the churn. Note that on synthetic data
Arm B raised the 5-of-5 core from 8 to 10 of 10 planted features while its
Kuncheva index fell slightly, 0.957 to 0.944, so this prediction is not a
foregone conclusion even in the direction it points.

V1 and V3 are deliberately in tension: the prediction is that averaging helps
and that it does not help enough. If V1 holds and V3 fails, the right conclusion
is that the published criticism was partly self-inflicted by the benchmark
configuration, and the documents must say so prominently rather than in a
footnote.

## 4. Reporting commitment

All four arms are reported in `BENCHMARKS.md` section 10 whichever way the
predictions fall, with the five-seed intervals, and the default settings are
revised if `m10` or `m25` holds up. A finding that the published figures were
measured at under-powered settings is reported as a flaw in the benchmark
configuration, not buried as a caveat on the result. Raw per-seed panels go to
`results_seed_stability/*_armA_m10/`, `_m25/`, `_t50/` and `_armB/`.

If V2 fails, the arm is reported as another trade alongside the budget and the
held-out ranking, and the honest summary becomes that reproducibility in this
regime cannot be had for free by any means tested.

## 5. Deviations

None yet.

### A confound recorded before any result exists

Written while the first arm was still on its first seed, so it binds the
reading of every arm below.

Each step reports its own cross-validated AUC as the **best** of its
`n_models` consensus pipelines, not their average: all three steps end with
`max(results, key=mean_auc)` (`step1_cleaning.py:1010`,
`step2_regularization.py:1196`, `step3_wrapper.py:1468`). The maximum of n
noisy estimates rises with n, so going from 5 models to 25 raises that number
whether or not anything improved, and it rises most for the step whose
per-model spread is widest.

What this does and does not touch. It does **not** decide which step wins:
`build_recommendation` ranks on `comparison_df`, which `compare_feature_sets`
builds by re-evaluating each panel itself with a single model, so the
one-standard-error rule never sees the maximum. It **does** set the per-step
AUC printed in the step tables and logs, and it is the training term the
generalisation gap is measured from, so a larger `n_models` widens the
reported gap on its own.

Consequences for the predictions: none. V1, V3 and V4 read stability indices
over delivered panels. V2 reads held-out test AUC, scored once on rows no model
saw. Neither passes through the maximum. The per-step AUC column is reported in
the results table for completeness and is **not** compared across arms, because
at different `n_models` it is not the same estimator.

This is a property of the package rather than of the experiment, and it is
logged as a separate finding for section 10 rather than fixed mid-experiment.

### What `armB` actually holds fixed

Also written before any result exists. Section 2 says `armB` "partitions the
variance" between the split moving and the replicate models moving. That is
not exactly what the code does. `--fixed-split` installs one train/test split
into every seed, but the CV folds are rebuilt inside the arm by
`make_cv_splitter(y_tr, n_classes, cfg)` from the per-seed config, and the
tuning draws and replicate bootstraps are seeded off `random_seed` as usual.
So `armB` fixes **which rows are held out** and nothing else.

V4 is read accordingly: a gain in `armB` bounds the contribution of the held-out
rows from below, and the churn that remains is fold variation plus tuning
variation plus replicate variation, not replicate variation alone. A clean
two-way partition would need a further arm that also pins the folds, which is
not run here. The harness docstring has been corrected to say this.

### The cost estimate in section 2 was wrong

Section 2 puts `armA_m10` at "roughly twice a baseline seed" and the batch at
"several hours in total". Measured: the published 5-model baseline ran five
GBM miRNA seeds in 47 minutes, and `armA_m10` is taking 20 to 35 minutes per
seed, so roughly 3x per seed rather than 2x, against four other Python jobs
competing for cores on the same machine. Extrapolated, the eight runs are
closer to a day than to several hours, with `armA_m25` alone about 12 of those
hours.

Nothing about the protocol changes. It is recorded because a pre-registered
cost that the run refutes should be corrected in the same document, and
because if `armA_m10` turns out flat on both cohorts then `armA_m25` is twelve
hours spent confirming a flat line, and dropping it would be a deviation worth
declaring here rather than a decision made quietly.

## 6. Outcome

### `armA_m10`, both cohorts, five seeds each: no detectable gain

The first arm is complete. Doubling `n_consensus_models` from 5 to the
package default of 10 does not improve reproducibility on either cohort, and
the two indices that nominally rise are the two that divide by a panel length.

| | GBM baseline | GBM m10 | OV baseline | OV m10 |
|---|---|---|---|---|
| Kuncheva | 0.688 [0.595, 0.781] | 0.626 [0.305, 0.947] | 0.430 [0.294, 0.566] | 0.406 [0.284, 0.528] |
| recurrent % | 35.7 [7.0, 64.4] | 38.5 [18.0, 58.9] | 12.5 [-6.9, 31.9] | 14.8 [-5.6, 35.2] |
| mean Jaccard | 0.544 | 0.498 | 0.294 | 0.274 |
| mean overlap | 0.864 | 0.719 | 0.557 | 0.530 |
| trustworthy % of panel | 61.0 | 71.4 | 34.1 | 41.7 |
| panel size | 8.2 | 7.0 | 8.8 | 9.6 |
| held-out test AUC | 0.8679 | 0.8767 | 0.8852 | 0.8606 |

The pattern is the same on both cohorts and it is not the one V1 predicts.
The three set-similarity measures all **fall**: Kuncheva by 0.062 and 0.024,
mean Jaccard by 0.046 and 0.020, mean overlap by 0.145 and 0.027. The
recurrent fraction rises by 2.7 and 2.3 points, and the trustworthy share by
10.5 and 7.6. **Not one of the ten comparisons separates**, so the correct
summary is no detectable change rather than a small gain.

Why the two families disagree is worth stating, because reporting only the
favourable pair would have read as a win. The recurrent fraction divides by
the union of all five panels and the trustworthy share divides by the mean
panel length, so both can rise when panels or unions shrink without any two
seeds agreeing more. Kuncheva, Jaccard and the overlap coefficient compare
panels with each other. When the length-normalised pair rises while all three
set-similarity measures fall, the panels did not become more alike.

Held-out AUC rose 0.0088 on GBM and fell 0.0246 on OV, intervals overlapping
heavily in both directions, so the arm neither pays nor charges for what it
failed to deliver. V2's tolerance is 0.01 and the OV drop exceeds it, which
is recorded here although V2 is stated for `m25`.

One thing did change, and it is not an artefact. The step chosen stabilised
on GBM, Step 2 on all five seeds against a 3 to 2 split for Step 3 at the
baseline. That is a real effect: the step ranking is computed by
`compare_feature_sets` re-evaluating each panel with a single model, so it
never passes through the best-of-n maximum recorded in section 5. On OV the
step choice did not stabilise, 3 of 5 on Step 3 against 2 of 5 at the
baseline. So more models made the step choice consistent on one cohort out of
two while leaving the panel contents alone on both.

`variance_report.py` reproduces every figure here and scores the predictions
mechanically. It compares arms only on the seeds they share, for the reason
in its `load` docstring: the recurrent set is "in at least k-1 of k panels",
so a part-finished arm read at 2 of 3 against a finished one at 4 of 5 is
scored against a weaker bar. Read that way mid-run, GBM m10 appeared to gain
31 points of recurrent fraction. On the shared seeds the same data gives 3.

### `armB`, both cohorts, five seeds each: the split is where the churn is

| | GBM baseline | GBM armB | OV baseline | OV armB |
|---|---|---|---|---|
| Kuncheva | 0.688 [0.595, 0.781] | **0.817 [0.751, 0.883]** | 0.430 [0.294, 0.566] | **0.672 [0.562, 0.782]** |
| recurrent % | 35.7 [7.0, 64.4] | **57.1 [42.3, 71.9]** | 12.5 [-6.9, 31.9] | **33.3 [8.5, 58.2]** |
| mean Jaccard | 0.544 | **0.704** | 0.294 | **0.526** |
| mean overlap | 0.864 | 0.851 | 0.557 | **0.739** |
| trustworthy % of panel | 61.0 | **83.3** | 34.1 | **62.5** |
| panel size | 8.2 | 9.6 | 8.8 | 11.2 |

Holding the train/test split fixed gains 21.4 and 20.8 points of recurrent
fraction, 0.129 and 0.242 of Kuncheva, 0.160 and 0.232 of mean Jaccard, and
22.4 and 28.4 points of trustworthy share. Mean overlap is the single
exception, flat on GBM at -0.013 and up 0.182 on OV. Against this, doubling
the consensus models on the same cohorts moved nothing in either direction.
**The churn is in which rows are held out, not in the replicate models.**

**V4 fails as written, and the reason is the test rather than the result.**
V4 required separation by the five-seed interval. Nothing separates, but the
misses are tiny where the measure is well behaved: on OV the Kuncheva
intervals miss by 0.004 and the Jaccard intervals by 0.001, and on GBM
Kuncheva misses by 0.030. The obstruction is the baseline's width, not Arm
B's: the baseline recurrent fraction spans 7.0 to 64.4 on GBM because its
panels are eight features long and barely identified at five seeds. A
prediction whose test cannot resolve a 21-point shift was mis-specified, and
that is recorded here as a flaw in V4.

Arm B's intervals are also two to ten times narrower than the baseline's,
recurrent 42.3 to 71.9 against 7.0 to 64.4 on GBM, trustworthy 79.2 to 87.5
against 24.6 to 97.4. Fixing the split does not only raise the indices, it
makes them measurable, which is arguably the more useful half of the finding.

Not a width artefact. Arm B's panels are 1.4 and 2.4 features longer, and
longer panels agree more by chance, but at these lengths the width-matched
null for the recurrent fraction is 0.0039% against 0.0024% on GBM and 0.0063%
against 0.0030% on OV. The correction is thousandths of a point on gains above
20 points.

The declared limit still binds: `--fixed-split` pins only which rows are held
out, while the folds, the tuning draws and the replicate bootstraps all still
move with the seed. Arm B's residual churn, Kuncheva 0.817 and 0.672 rather
than 1.0, therefore includes those, and the gain above is a lower bound on
what the split contributes.

### `armA_t50`, GBM: tuning cannot reach the panel at all

Not a weak effect. An exact one. All five stability indices come back
**identical** to the baseline, to every decimal: Kuncheva 0.688, recurrent
35.714%, mean Jaccard 0.544, mean overlap 0.864, trustworthy 60.976%, panel
size 8.2. Checking the panels themselves rather than their summaries, the
last completed step's panel is **bit-identical on 5 of 5 seeds**.

The architecture explains it. `quick_tune_iterations` tunes the pipelines that
*score* a panel, and those tuned pipelines reach `build_consensus_pipeline`
for the step evaluations. The models that *select* do not see them:
`_build_stage_model(algorithm, stage, seed, colsample, device, n_jobs)` in
Step 2 and `_build_rfecv_estimator(algorithm, seed, device, n_jobs)` in Step 3
take explicit parameters, and `tuned_pipelines` is read in those modules only
to recover the XGB device. So the tuning budget is structurally incapable of
changing which features are selected, and the exact zeros are the correct
answer rather than a measurement failure.

It does not follow that the arm changed nothing a user would see. Held-out
test AUC moved on 4 of 5 seeds, by up to +0.0341, because the scoring models
are the tuned ones. And on seed 2 the extra tuning flipped the recommendation
from Step 3 to Step 2, which replaced an 8-feature delivered panel with a
101-feature one. The step sequence went from Step 3, 3, 2, 3, 2 at the
baseline to Step 3, 2, 2, 3, 2, so tuning moved the step choice without
making it any more consistent.

Read as a lever, `armA_t50` fails for a stronger reason than the other arms:
not "it did not help" but "it cannot help, by construction". Read as a
hazard, it is the opposite of a fix, since on one seed in five it swung the
delivered panel by an order of magnitude through the step choice alone.

**A prediction for the pending OV arm, recorded before it runs.** Because the
cause is architectural rather than statistical, OV's last-step panels at t50
must also be identical to OV's baseline on all five seeds. If they are not,
this explanation is wrong and something routes tuning into selection that the
call signatures above do not show.

**Confirmed.** OV's last-step panels are identical on 5 of 5 seeds, so 10 of
10 seeds across the two cohorts, and OV's five stability indices match the
baseline to every decimal as GBM's did. OV's step choice never moved either,
so its delivered panels are identical too and its mean held-out AUC changes by
-0.0000, although individual seeds move by up to 0.0081 in both directions.
The architectural reading is the right one: a tuning budget cannot change a
SelectOmics panel, only the score attached to it and, through that score, which
step is recommended.

### `armA_m25`, GBM: V1 fails in the opposite direction, and the reason is a gate

| GBM | baseline, 5 | m10 | m25 |
|---|---|---|---|
| Kuncheva | 0.688 [0.595, 0.781] | 0.626 | **0.532 [0.254, 0.810]** |
| recurrent % | 35.7 [7.0, 64.4] | 38.5 | **19.4 [-22.4, 61.1]** |
| mean Jaccard | 0.544 | 0.498 | **0.403** |
| trustworthy % of panel | 61.0 | 71.4 | 50.8 |
| panel size | 8.2 | 7.0 | 11.8 [3.3, 20.3] |
| held-out AUC | 0.8679 | 0.8767 | 0.8649 |

V1 predicted both the recurrent fraction and Kuncheva would be higher at 25
models. Both are **lower**, so V1 fails on GBM, and V3 holds only as a
consequence of that failure. V2 holds: panel size, trustworthy share and
held-out AUC all stay inside the baseline interval and AUC moves by -0.0030.

The degradation is one seed, not a trend. Per-seed last-step panel lengths are
`[10, 8, 5, 11, 7]` at the baseline, `[8, 7, 5, 8, 7]` at m10 and
`[8, 8, 5, 9, 29]` at m25. Four of the five m25 seeds are **tighter** than the
baseline. Seed 5 alone reaches 29 features and drags every index down through
the union.

Tracing that seed through the steps gives the mechanism exactly:

| GBM seed 5 | Step 2 output | Step 3 output | Step 3 CV AUC |
|---|---|---|---|
| baseline, 5 models | 99 | 7 | 0.8332 |
| 25 models | 29 | 29 | 0.885, identical to Step 2 |

Agreement across 25 models tightened Step 2 from 99 features to 29, which is
the intended effect of the setting. But `MIN_FEATURES_FOR_RFECV` is 30 and
`step3_wrapper.py:303` skips Step 3 outright below it, returning its input
unchanged. Step 2 landed one feature under the gate, Step 3 switched itself
off, and the delivered panel came out at 29 features instead of 7.

**So a stricter Step 2 produced a final panel four times longer and markedly
less reproducible, through a cliff at 29 against 30.** This is a design
interaction between `n_consensus_models` and a hard feature-count threshold,
not a statistical fluctuation, and it matters more than the arm's stated
purpose. It also means m25 is not evidence that averaging harms
reproducibility. It is evidence that a hard gate can inverse the effect of a
setting that was otherwise working.

The gate's own rationale is sound in isolation: a panel that narrow has been
filtered to near-purity, so recursive elimination would cut true features
rather than noise. The flaw is that crossing it is invisible and discontinuous.
Two configurations one feature apart deliver 7 features and 29.

**A prediction for the pending OV arm, recorded before it runs.** If this
reading is right, OV m25 degrades only if some seed's Step 2 output also lands
just below 30. If no OV seed crosses the gate, OV's indices should move little
in either direction, and certainly not fall by 16 points. A fall on OV without
a gate crossing would refute the explanation.

### `armA_m25`, OV: the gate prediction tested, and half of it wrong

OV improves on every index at 25 models: recurrent fraction 12.5% to 22.2%,
Kuncheva 0.430 to 0.500, mean Jaccard 0.294 to 0.359, mean overlap 0.557 to
0.626, trustworthy share 34.1% to 54.1%, panel size 8.8 down to 7.4, held-out
AUC -0.0019.

The prediction recorded above was that OV would degrade only if some seed's
Step 2 output landed just below 30, and that absent a gate crossing OV's
indices "should move little in either direction, and certainly not fall by 16
points". **The first half is confirmed and the second half is wrong.** No OV
seed comes near the gate: Step 2 returns 80, 88, 79, 89 and 86 features at 25
models, Step 3 ran on all five, and every panel came out shorter. OV did not
fall. But it did not move little either; it rose by 9.7 points of recurrent
fraction and 0.070 of Kuncheva, which is a material improvement rather than
noise. I predicted the absence of harm correctly and the presence of benefit
not at all.

What 25 models does to Step 2 is the same on both cohorts: it tightens it on
all ten seeds, from 93 to 116 features down to 29 to 89, and the final panel
gets shorter on 9 of the 10. The single exception is GBM seed 5 at exactly 29,
one under the gate.

How much of GBM's damage is the gate? Dropping seed 5 from both arms, which
keeps the comparison like for like, the baseline reads 53.8% recurrent and
Kuncheva 0.693 against 50.0% and 0.660 at 25 models. GBM's underlying response
is therefore mildly negative, -3.8 points and -0.033, and the gate converts
that into -16.4 and -0.156. So the gate accounts for most of GBM's fall but
not all of it, and `n_consensus_models` is cohort-dependent rather than a
general lever.

## 7. The predictions, settled

**V1, more consensus models improves reproducibility: FAILS as registered.**
It required the recurrent fraction and Kuncheva to be higher at 25 models on
**both** cohorts. OV delivers both, GBM delivers neither. The registered form
is a conjunction, so it fails, and the finding it was reaching for survives in
weaker form: more models can help, on one of the two cohorts tested, and does
nothing at the package default on either.

**V2, it costs nothing it was not already costing: HOLDS on both cohorts.**
At 25 models, panel size, trustworthy share and held-out AUC all fall inside
the baseline's five-seed interval, and AUC moves by -0.0030 on GBM and -0.0019
on OV, both inside the 0.01 tolerance. Panels are shorter on 9 of 10 seeds.
Whatever more models does or does not buy, it does not charge for it.

**V3, the improvement stays below 60% recurrent: HOLDS on both cohorts**, at
19.4% and 22.2%. It holds on GBM only as a consequence of V1 failing there, so
it is weak evidence on that cohort. On OV it is the intended reading: a real
improvement that still leaves the recurrent fraction far below the level no
method has reached on real data.

**V4, the split dominates the models: FAILS as registered, and the test was
mis-specified.** It required separation on the five-seed intervals. The point
estimates move 21.4 and 20.8 points of recurrent fraction and 0.129 and 0.242
of Kuncheva, the largest effect any arm produced, and nothing separates because
the baseline intervals are too wide, missing by 0.004 on OV's Kuncheva and
0.001 on OV's Jaccard. A prediction whose test cannot resolve the largest
effect in its own experiment was badly stated. The substantive claim stands on
the point estimates, the narrowed intervals and the width-matched null, and the
registered verdict is recorded as a failure regardless.

### What the four arms say together

The churn is in which samples were used to select. Averaging more models at the
selection stage is cohort-dependent and never large; tuning more cannot reach
selection at all; holding the split still is worth more than everything else
and cannot be shipped, because a user has one dataset and one split. The
shippable form of the finding is to select on all the data and take performance
from nested cross-validation (`enable_nested_cv`), which removes the split from
the panel entirely at the cost of the single held-out number. **That is the one
route with evidence behind it and it has not been measured end to end.** It is
the obvious next experiment and it is not in this document.

Two defects surfaced that were not what any arm was looking for, and both are
reported in `BENCHMARKS.md` section 10.9: the per-step CV AUC is the best of
`n_consensus_models` rather than their average, and Step 3's 30-feature gate
makes a stricter Step 2 deliver a longer panel.

## 8. A fifth arm, registered after the first four settled

Section 7 closes the four arms with one conclusion: the churn is in which
samples were used to select, not in the models doing the selecting. The
practical form of that conclusion is not Arm B, which cannot be shipped because
a user has one dataset and one split, but selecting on every row and taking
performance from nested cross-validation. That is a new candidate fix, so it
gets a new arm and new predictions, written here before any Arm C result exists.
At the time of writing the Arm C run is 9 minutes into its first seed and
`results_seed_stability/*_armC/` holds no result files.

**These predictions are not independent of the first four.** They were written
knowing Arm B's numbers, which is the entire reason the arm exists. This is a
sequential design, not a replication, so a prediction that holds here should be
read as a consistency check on the Arm B result rather than as independent
confirmation of it.

### Protocol

Two halves, because selecting on all the data moves where performance comes from
as well as where the panel comes from.

| Half | What runs | What it measures |
|---|---|---|
| `armC` | `seed_stability.py --all-data`, both cohorts, seeds 1 to 5 | the panel, with every row available to selection |
| nested | `nested_recommendation.py --seed`, both cohorts, seeds 1 to 5 | performance, from five outer folds instead of one held-out split |

Arm C selects on all 244 GBM rows and all 284 OV rows and holds nothing out, so
it reports no test AUC at all. That is the point rather than an omission: the
single held-out number is what the nested half replaces.

One asymmetry to keep in view when reading V5 and V6. Arm B pins one split into
every seed, so its selection sample is already identical across seeds and it
already has zero split-induced panel variance. Arm C's only structural
advantage over Arm B is therefore 25% more rows to select on, not the removal of
split variance, which Arm B had removed by pinning. What Arm C adds over Arm B
is not a further variance reduction but shippability.

### Predictions

**V5. Arm C lands near Arm B, not near perfect.** The remaining seed dependence
in both arms is identical, the folds, the tuning draws and the replicate
bootstraps, so Arm C's recurrent fraction is within 10 points of Arm B's on both
cohorts and its Kuncheva index stays below 0.95.
*Fails if* Arm C clears 0.95 on either cohort, which would mean the folds and
bootstraps contribute almost nothing and nearly all of Arm B's residual churn
was the 20% exclusion after all; or if Arm C falls more than 10 points below Arm
B, which would mean more selection samples makes selection less reproducible and
would need explaining before anything else here could be read.

**V6. Arm C is worth at least what Arm B was.** The recurrent fraction gain over
the Arm A baseline is at least 20 points on both cohorts, against Arm B's
measured 21.4 and 20.8.
*Fails if* either cohort gains less than 20 points, which would mean the
shippable form of the fix is worth materially less than the diagnostic that
motivated it. This is the prediction that decides whether section 10.9's closing
recommendation survives as written.

**V7. The panel gets longer.** Arm C's mean delivered panel size is at or above
Arm B's on both cohorts, because more rows carry more features past the
stability threshold.
*Fails if* panels shrink, which would contradict Arm B's own direction, where
panels ran 1.4 and 2.4 features longer than baseline.

**V8. The nested estimate is steadier across seeds than the single held-out
number.** Across five seeds the spread of the nested mean AUC is smaller than
the spread of Arm A's held-out test AUC, on both cohorts.
*Fails if* the nested estimate moves as much or more, which would mean selecting
on all the data trades a stable panel for an unstable performance number, and
the exchange would then not obviously be worth making.

V5 and V6 are deliberately in tension in the same way V1 and V3 were: the
prediction is that the fix is worth shipping and that it does not come close to
solving the problem.

### What the nested half already shows at one seed

The published `results_nested_*.csv` files were measured at the config default
seed on 11 September. They are read here as an input, not offered as a
prediction.

| | Recommended step | Nested AUC | Panel size | Step 2 nested AUC | Step 2 size |
|---|---|---|---|---|---|
| GBM miRNA | Step 3 in 5 of 5 folds | 0.8369 +/- 0.0759 | 18.6 | 0.8466 | 164.6 |
| OV miRNA | Step 3 in 5 of 5 folds | 0.8768 +/- 0.0185 | 22.2 | 0.8831 | 125.4 |

Two things follow, and neither is new, which is what makes them worth stating.
Step 2's panel beats Step 3's on 8 of the 10 outer folds, by a mean 0.0097 and
0.0062, so nested cross-validation reproduces the held-out ranking finding of
section 10 on folds that selected neither panel. And the recommendation chose
Step 3 in all 10 folds although the inner score preferred Step 3 in only 6 of
them, which is the one-standard-error rule breaking ties toward the shorter
panel. The nested half therefore has to be read with that known bias in view: it
measures whether the estimate is steadier across seeds, not whether the choice
is right.

### Reporting commitment

Arm C and the nested seeds are reported in `BENCHMARKS.md` section 10.9
whichever way V5 to V8 fall, and section 10.9's closing recommendation is
rewritten rather than annotated if V6 fails. Raw panels go to
`results_seed_stability/*_armC/`. The per-seed nested runs go to
`results_nested_seeds/`, a separate directory because
`nested_recommendation.py --report` globs `results_nested_*.csv` and groups by
`(dataset, fold)`: pooling five seeds beside the published files would put five
different fold 1 panels under one label and corrupt the published report
silently.

Cost, stated with the record of the previous two estimates in mind, both of
which were wrong. Arm C is selection only and should be close to one baseline
seed, but the first GBM seed had not finished at 9 minutes, so the earlier
projection of about 2 minutes per seed was already wrong and 25 minutes for both
cohorts is a floor rather than an estimate. The nested half is measured, not
projected: 30.0 minutes for GBM and 21.1 for OV per seed, so about 4.3 hours for
five seeds on both cohorts.

## 9. Outcome of the fifth arm

Arm C ran on both cohorts at five seeds each, and the nested half ran at the
same five seeds on both. Nothing was added to the protocol after section 8 was
written.

### `armC`, both cohorts: the only arm that clears its own error bars

| | GBM baseline | GBM Arm C | OV baseline | OV Arm C |
|---|---|---|---|---|
| Kuncheva | 0.688 [0.595, 0.781] | **0.844 [0.793, 0.895]** | 0.430 [0.294, 0.566] | **0.809 [0.682, 0.936]** |
| mean Jaccard | 0.544 [0.446, 0.642] | **0.743 [0.670, 0.816]** | 0.294 [0.184, 0.404] | **0.699 [0.517, 0.881]** |
| mean overlap | 0.864 [0.725, 1.003] | 0.907 [0.879, 0.935] | 0.557 [0.430, 0.684] | **0.879 [0.770, 0.988]** |
| recurrent % | 35.7 | 62.5 | 12.5 | 52.9 |
| trustworthy % | 61.0 | 82.0 | 34.1 | 80.4 |
| panel size | 8.2 | 12.2 | 8.8 | 11.2 |

Bold marks a separation from the baseline's five-seed interval.

**The strongest result here was not predicted and is therefore exploratory.**
Arm C separates from the baseline on 2 of 5 measures on GBM and 3 of 5 on OV,
and every other arm in this pre-registration, Arm B included, separates on 0
of 5 on both. None of V5 to V8 asked about separation counts across arms. The
comparison was constructed after the numbers were in hand, and it should be
read as the hypothesis for a third cohort rather than as a tested claim.

### The four predictions, settled

**V5 FAILS as written, and the test was mis-specified by me.** The headline
sentence says Arm C's recurrent fraction is "within 10 points of Arm B's",
which is two-sided, while the fail clause names only a fall of more than 10
points and a Kuncheva above 0.95, which is one-sided. GBM came in at +5.4
against Arm B and passes both readings. OV came in at +19.6 and passes the
clause while failing the sentence. Scored on the clause as registered, V5
holds; scored on the sentence, it fails on OV. Both readings are printed by
`variance_report.py` rather than resolved in the direction that flatters the
result.

The reasoning behind V5 was wrong in a way worth recording separately. Section
8 argued that Arm B had already pinned the selection sample, so Arm C could
only add 20% more rows and the two should land together. On GBM they did. On
OV, putting the held-out rows back was worth nearly twice what pinning the
split was: Arm B gained 20.8 points over the baseline and Arm C gained 40.4.
Sample count, not split variance, is doing most of the work on that cohort,
and section 8 predicted the opposite.

**V6 HOLDS on both.** The gain over the Arm A baseline is 26.8 points on GBM
and 40.4 on OV, against the registered bar of 20. Section 10.9's closing
recommendation therefore survives, and is now a shippable setting rather than
a direction. Note the interval caveat: V6 was registered on point estimates,
and the recurrent fraction's own intervals still overlap the baseline's on
both cohorts. The separations are on Kuncheva, Jaccard and overlap.

**V7 HOLDS on both**, at +2.6 features on GBM and exactly +0.0 on OV, where
Arm B and Arm C both deliver 11.2. Against the baseline the panels are 49% and
27% longer, which is the cost side of the arm.

**V8 HOLDS on both, more strongly than predicted.** The single held-out AUC
moved across the five seeds with a standard deviation of 0.0205 on GBM and
0.0413 on OV; OV's ranged from 0.8406 to 0.9314. The five-fold nested estimate
of the same quantity moved by 0.0101 and 0.0080, which is 0.49 and 0.19 times
as much, and sat within 0.010 of the held-out mean on both. So the arm steadies
the performance number as well as the panel, and on OV it steadies it more.

### What shipping it required, and one bug it exposed

The mode was not reachable from the public API. `test_size` is validated to the
open interval (0, 1), so a zero-size test set was refused at construction, and
`enable_nested_cv` runs after the ordinary run as an extra estimate without
changing where the delivered panel comes from. Arm C reached it by handing an
empty test frame and `y_test=None` straight to `_adopt_split`, a private entry
point. An earlier draft of section 10.9 recommended `enable_nested_cv` for this
purpose and was wrong about what that flag does.

It is now `select_on_all_data`, which requires `enable_nested_cv` and refuses
to construct without it, because a panel selected on everything with no
generalisation estimate behind it is a worse run than the one it replaces.
`enable_final_test_evaluation` is switched off automatically with a warning,
since it defaults to True and raising would have failed for every user of the
mode rather than for one who asked for something contradictory.

Building it exposed a defect that would have broken the feature on first use.
Both inner pipelines, `rank_steps_on_holdout` and `run_nested_cv`, construct
their inner config as a copy of the outer one with `enable_nested_cv` forced to
False. A copy that also inherited `select_on_all_data=True` would hit the new
requirement and raise in the constructor, so every nested fold and every
held-out ranking fold would have died. Both now override the flag to False,
which is correct on its own terms as well: each is handed its split by
`_adopt_split` and never calls `create_train_test_split` at all. There is a
test for the mechanism and not only for the symptom.

## 10. The comparison the fifth arm was missing

Section 9 reported Arm C as the only configuration whose agreement separates
from its own baseline. That is a claim about SelectOmics against SelectOmics.
The reproducibility criticism in `BENCHMARKS.md` section 10 is comparative, and
LASSO and elastic net had only ever been measured on a split, so section 9 did
not license any claim against them. This arm supplies the missing half: the
same two comparators, the same cohorts, the same five seeds, every row
available to selection, through the package's own `select_on_all_data` rather
than a bypass.

**No prediction was registered before running it.** The arm was added after
section 9 was written, in response to the observation that its comparison was
not like for like, and the result is reported here as a measurement rather than
as a test of anything.

### Result: the comparators gain more, and the comparison reverses

| every row selects | Kuncheva | recurrent % | panel | chance at that width |
|---|---|---|---|---|
| SelectOmics, GBM | 0.844 | 62.5 | 12.2 | 0.008% |
| LASSO, GBM | 0.997 | 100.0 | 88.8 | 4.1% |
| elastic net, GBM | 1.000 | 100.0 | 101.0 | 6.3% |
| SelectOmics, OV | 0.809 | 52.9 | 11.2 | 0.006% |
| LASSO, OV | 1.000 | 100.0 | 89.0 | 4.2% |
| elastic net, OV | 1.000 | 100.0 | 99.0 | 5.9% |

On the three tiers where SelectOmics has no all-rows arm the comparators behave
the same way: 0.99 to 1.00 agreement on BRCA miRNA, BRCA mRNA and the synthetic
cohort, separating from their own split-based arms on 5 of 5 measures in every
case bar LASSO on synthetic, which started at 0.920.

The comparators' panels are seven to eight times wider and wider panels agree
more by chance, so the last column gives the width-matched null at each width.
At 4% to 6% against an observed 100% it cannot account for the result.

**Mechanism.** Both comparators fit one penalised multinomial logistic
regression on the whole matrix and threshold the coefficients at their mean. A
convex problem has a single optimum, so a fixed design matrix gives one answer
and the seed reaches nothing but the solver's coordinate ordering. Their
instability in section 10.2 was the split, all of it. SelectOmics is a
resampling consensus procedure whose seed drives bootstrap row draws, CV folds,
tuning draws and tree seeds, and fixing the design matrix removes none of them.

### What this does to the conclusions of sections 7 and 9

V6 still holds: Arm C gains more than 20 points of recurrent fraction over the
baseline on both cohorts. What changes is what that gain means. Read against
SelectOmics's own baseline it is the only configuration of five that works.
Read as an answer to the published criticism it fails, because the criticism is
comparative and the comparison is worse after equalising the protocol than
before it: section 10.2's split-based measurement found the three methods
indistinguishable on GBM miRNA, and the all-rows measurement does not.

Two things follow for how the setting is described. It is the right default for
a SelectOmics user, because it improves the panel at no cost to accuracy and
replaces the held-out number with a steadier estimate. It is not evidence that
the method is competitively reproducible, and section 10.9 no longer says the
60% ceiling was beaten, because lifting the protocol lifts the comparators to
100%.

### The open question this leaves

SelectOmics's residual churn under Arm C is its own resampling, not the split.
The m10 and m25 arms tested whether more averaging helps and found it does not,
but both were measured with the split still moving, where split noise
dominated. Whether more consensus models help once the split is fixed is a
different question and has not been asked. It is cheap to ask: `--models 25
--all-data` on both cohorts. No prediction is recorded here because the arm has
not been designed yet.

## 11. Does averaging help once the data is fixed?

Section 10 closes with this question and declines to predict it. The arm is now
designed, so the predictions are written here, before it runs. Nothing is on
disk: `results_seed_stability/*_armC_m10/` and `*_armC_m25/` do not exist.

### Why the earlier answer may not transfer

Sections 6 and 7 found more consensus models useless: at 10 the similarity
measures mostly fell, at 25 the two cohorts disagreed, and nothing separated.
Both arms were measured with the split still moving, and that matters for the
mechanism. Step 2 aggregates by hard per-replicate voting against a stability
threshold, so what averaging can fix is the sampling noise in each feature's
vote proportion around its true inclusion probability. When the split moves,
the underlying probabilities move with it, because the data itself is
different, and no number of replicates estimates a moving target better. Under
Arm C the data is identical across seeds, so the target is fixed and averaging
is finally doing the job it is for.

That is a reason to expect a different answer, not a guarantee of one. The
countervailing risk is the gate from section 6: at 25 models on the split arm
GBM got worse because Step 2 tightened to 29 features, one under
`MIN_FEATURES_FOR_RFECV`, so Step 3 switched itself off and the panel came out
four times longer. Tighter agreement makes that crossing more likely, not less.

### Protocol

`seed_stability.py --all-data --models {10,25}`, both cohorts, seeds 1 to 5,
everything else as `COMMON`. Written to `{tier}_armC_m10` and `{tier}_armC_m25`,
so Arm C at 5 models is untouched and the three form a trend. Compared against
`armC` on the same five measures with the same delete-one intervals. Cost: Arm
C ran at about 9 minutes per seed and 25 models tripled a baseline seed on the
split arm, so expect roughly 28 minutes per seed at 25 and 19 at 10, about six
hours in total. The last two cost estimates in this document were both wrong,
so treat that as a floor.

### Predictions

**V9. More consensus models help once the data is fixed.** The Kuncheva index
at `armC_m25` is higher than at `armC` on both cohorts, and higher at
`armC_m10` than at `armC` on both.
*Fails if* either cohort is flat or worse at either setting, which would mean
the residual churn under Arm C is not replicate sampling noise either, and that
nothing in the averaging stage can reach it. That is the outcome that would
retire the whole "more averaging" family of fixes rather than qualify it.

**V10. If a cohort falls, the gate is why.** On any seed whose delivered panel
is longer at `armC_m25` than at `armC`, Step 2's output is between 29 and 31
features inclusive.
*Fails if* a panel lengthens with Step 2's output well clear of 30, which would
mean there is a second mechanism coupling tighter agreement to longer panels
and that section 6's explanation was incomplete.

**V11. It does not close the comparator gap.** Even at 25 models on every row,
the Kuncheva index stays below 0.99 on both cohorts, the level LASSO and
elastic net reach in section 10.
*Fails if* either cohort reaches 0.99, which would mean the gap measured in
section 10 is a settings artefact rather than a property of the method, and
section 10.9 and section 11 would both need restating again.

V9 and V11 are in tension on purpose, in the same way V1 and V3 were: the
prediction is that averaging finally helps and that it does not help enough to
change the comparative conclusion. If V9 and V11 both hold, the honest summary
is that `n_consensus_models` is worth raising only in combination with
`select_on_all_data`, and that neither makes the method competitively
reproducible against a convex selector.

### Reporting commitment

All four cells are reported whichever way V9 to V11 fall, in `BENCHMARKS.md`
section 10.9 and in section 11's result 5. If V9 holds, the package default of
10 is re-examined in combination with `select_on_all_data` and section 6's
"more models does nothing" is restated as conditional on the split moving
rather than left as a general claim. If V11 fails, the comparative conclusion
reached in section 10 of this document is withdrawn.

## 12. Outcome of the model sweep

Run 31 October 2026 on both cohorts at the registered five seeds. Scored by
`variance_report.py`, section 12 of its output, so the verdicts below are
printed by the harness rather than asserted here.

| cohort | models | Kuncheva | recurrent % | panel |
|---|---|---|---|---|
| GBM miRNA | 5 (`armC`) | 0.844 | 62.5 | 12.2 |
| GBM miRNA | 10 | 0.804 | 64.7 | 11.8 |
| GBM miRNA | 25 | 0.868 | 71.4 | 11.2 |
| OV miRNA | 5 (`armC`) | 0.809 | 52.9 | 11.2 |
| OV miRNA | 10 | 0.789 | 60.0 | 10.4 |
| OV miRNA | 25 | 0.784 | 56.2 | 10.0 |

### V9 FAILS

The Kuncheva index was predicted to rise at both settings on both cohorts. It
rises in 1 of 4 cells, GBM at 25 models, and no cell separates from `armC`'s
five-seed interval. OV falls at both settings.

The registered fail clause named the consequence in advance: this is the
outcome that retires the whole "more averaging" family rather than qualifying
it. The residual churn under Arm C is not replicate sampling noise, so nothing
in the averaging stage reaches it.

The two measures point opposite ways and the reason is panel width. Panels
shorten as models are added, 12.2 to 11.2 and 11.2 to 10.0, and the recurrent
percentage is not corrected for width while the Kuncheva index is. A shorter
panel recurs more readily by chance, which is the confound section 10.2 built
the width-matched null for. The corrected measure is the one to read, and it
is the one that does not improve.

### V10 FAILS

First, why it could not be scored when this was written. The prediction reads
Step 2's output off the per-step validation table, and `select_on_all_data`
turns the held-out evaluation off, so no Arm C run records a `comparison_df`
for any seed. The prediction was registered against a table the arm does not
produce, which is a mistake in writing it rather than a result.

That is fixed at the source: `seed_stability.run_seed` now records each step's
output size, vote level, agreement and outcome directly from the step results,
so the question is answerable for every arm. The antecedent is not vacuous
either, which had to be checked before the fix was worth making: panels
lengthen at `armC_m10` on OV seeds 1 and 2, and at `armC_m25` on OV seed 5.
V10 names `armC_m25`, so seed 5 is the case, and `v10_probe.py` re-runs it into
its own directory so that evidence predating the
`relax_consensus_intersection` floor change is not overwritten.

**It fails, and the registered mechanism is not involved at all.** The re-run
reproduces the published panels exactly, 10 features at `armC` and 12 at
`armC_m25`, so the arm is reproducible seed for seed:

| | Step 1 | Step 2 | Step 3 | Panel |
|---|---|---|---|---|
| `armC` (5 models) | 126, unanimous | 121, unanimous | 10 at 3 of 5 | 10 |
| `armC_m25` | 126, unanimous | 107, unanimous | 12 at 15 of 25 | 12 |

Step 2 returned 107 features, not 29 to 31. The Step 3 entry gate is
`MIN_FEATURES_FOR_RFECV = 30` and both runs are three to four times clear of
it, so both fired Step 3 normally and the cliff was never approached. Section
6's explanation of this non-monotonicity was wrong.

**What is actually happening is milder than what was registered.** Raising the
replicate count makes unanimity at Step 2 a stricter test, so Step 2 returns
less: 121 features at 5 replicates, 107 at 25. Step 3 then relaxed to the same
agreement in both runs, 0.6, reached as 3 of 5 and as 15 of 25. At that same
agreement level, 12 of the 107 features cleared the bar where only 10 of the
121 had, which is 11.2% against 8.3%.

So the smaller candidate set is the one Step 2 was more confident about, and
Step 3's models agree about a larger share of it. The longer panel is not a
gate artefact and is not less well supported: it is 12 features at 60%
agreement drawn from a purer pool, against 10 features at the same 60%
agreement drawn from a more dilute one. The non-monotonicity in panel LENGTH is
real and still worth recording, but it is not the non-monotonicity in panel
QUALITY that section 6 implied, and the Step 3 gate cliff is a separate matter
that this seed says nothing about.

Reproduce with `python v10_probe.py`.

### V11 HOLDS

The best of the six cells is 0.868, below the registered 0.99. LASSO and
elastic net reach 0.997 to 1.000 on the same rows. Averaging does not close the
gap even when handed the fixed design that made the comparators deterministic.

### What V9 and V11 say together

The tension registered in section 11 resolves on the pessimistic side of both:
averaging does not help and it does not help enough to matter. The honest
summary is simpler than the one prepared for: `n_consensus_models` is not a
reproducibility lever at either setting of `select_on_all_data`, and section 6's
"more models does nothing" stands as a general claim about this package rather
than as one contingent on the split moving.

Reported in `BENCHMARKS.md` section 10.9 and in section 11's result 5, as
committed.
