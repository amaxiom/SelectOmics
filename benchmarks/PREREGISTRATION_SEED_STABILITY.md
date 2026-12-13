# Pre-registration: is the delivered panel stable across seeds?

**Written 2026-10-05, before any seed-stability run existed.**

## 1. The gap this fills

Every stability number this project has published varies the **data**, not the
seed:

- The synthetic Kuncheva index of 0.690 regenerates the dataset for each seed
  (`data_seed = seed * 97 + 13` in `benchmark_synthetic.py`), so it measures
  reproducibility across freshly drawn cohorts.
- The real-data figures, LGG 0.541, COAD 0.245 and BRCA 0.416 on the merged
  matrix, vary the cross-validation fold, so they measure reproducibility
  across patient subsets.

Neither answers the question a user asks when the cohort is fixed and the panel
is the product: **re-run the pipeline with a different seed on the same data,
and how much of the panel comes back?** That has never been measured here.

## 2. What a seed controls, and what that means for the design

`config.random_seed` seeds both the train/test split
(`create_train_test_split` passes it to `train_test_split`) and every consensus
replicate. Changing it therefore changes the split as well as the models, so a
plain sweep cannot separate the two. Two arms are declared:

**Arm A, re-running with a different seed.** `random_seed` varies across the
whole pipeline through the public API, so the split and the models both move.
This is what a user experiences when they change the seed, and it is the
headline measurement. It bundles two sources of variation, and the report will
say so.

**Arm B, same split, different models.** One split is created once, then each
seed installs that same split via `_adopt_split`, the pattern the package's own
nested cross-validation uses, so only the replicate models differ. Run on the
synthetic tier only, to decompose Arm A. Arm B reaches into a private method
and that is recorded as a limitation.

## 3. Tiers, in the order they run

| Tier | Data | Why |
|---|---|---|
| 1. Synthetic | one fixed `omics_standard` matrix (n=100, p=2000, 10 informative) | ground truth is known, so recurrence can be scored against the planted features; cheapest, so it runs first |
| 2. Benchmark | BRCA mRNA | the clean cohort with no unconfirmed features, and the one that produced the PAM50 result |
| 3. Examples | GBM miRNA and OV miRNA | the layers the shipped notebooks deliver, at a size that makes five runs affordable |

**Five seeds per tier**, seeds 1 to 5. Settings match the shipped notebooks:
XGBoost, `n_consensus_models=5`, `quick_tune_iterations=10`, `n_bootstrap=30`,
all steps enabled. Nothing is tuned per tier.

## 4. What is measured

For each tier, over the five delivered panels (the **recommended** panel, not
the last step's):

- **core size**: features present in all five panels.
- **union size**: distinct features across the five.
- **mean pairwise Jaccard** between panels.
- **Kuncheva index** across the five panels, comparable with the published
  figures.
- **panel size** per seed, and its spread.
- On tier 1 only, where ground truth exists: precision, recall and F1 of each
  panel, and of the core, against the planted features.
- On tier 2 only: whether the recurrent features are the PAM50 members or the
  volatile ones.

## 5. Predictions

**S1. The core is a minority of the panel.** Fewer than half the features in a
typical panel appear in all five seeds.
*Fails if* the core is half the panel or more.

This is a prediction of instability, made because the fold-level evidence
already points that way: across ten folds, COAD retained **no** feature in all
ten, LGG three and BRCA four.

**S2. Seed variation is smaller than data variation.** Arm B's core, on the
synthetic tier, is larger than Arm A's core on the same tier.
*Fails if* holding the split fixed does not increase the core, which would mean
the instability is algorithmic rather than a consequence of resampling.

**S3. What recurs is what is real.** On the synthetic tier the core has higher
precision against the planted features than a single seed's panel does.
*Fails if* the core's precision is not above the mean single-seed precision.

S3 is the one with a practical consequence: if it holds, then running a handful
of seeds and keeping the intersection is a better panel than any single run,
and that is a cheap change to recommend. If it fails, recurrence is not
evidence of truth and the idea should be dropped.

## 6. Reporting commitment

All three tiers are reported whichever way the predictions fall, in
`BENCHMARKS.md` and in the preprint's limitations. A tier that cannot be
completed for runtime reasons is reported as not run, with the reason, and not
quietly dropped. Raw per-seed panels are committed under
`results_seed_stability/`.

## 7. Deviations

**2026-10-05. Tier 2 runs on BRCA miRNA; BRCA mRNA is deferred, not dropped.**

Tier 1 ran as written. Tier 2 on BRCA mRNA (671 x 11,343) did not complete: two
attempts were killed by the session's background time limit, the second with the
longest timeout available. The cost was then measured from the completed BRCA
benchmark, where SelectOmics averages 7,537 s per fold on mRNA (maximum 9,492)
against 783 s on miRNA. A seed-stability run is a full pipeline, tuning, Step 0,
all steps, three validation protocols and the final test, so it is strictly more
work than one benchmark fold, which puts five mRNA seeds in the region of 15 to
25 hours.

Tier 2 therefore runs on **BRCA miRNA**, 671 samples x 286 features, the same
cohort and the same protocol on a cheaper layer. BRCA mRNA is still the
preferred layer and is being run separately, outside the time limit, one seed
per invocation; the harness skips a seed already on disk, so the tier can be
completed incrementally. Whatever seeds finish are reported beside the miRNA
result, and if none finish the mRNA layer is reported as not run, with this
reason, per section 6.

**Resolved 2026-10-06. BRCA mRNA completed, all five seeds, and is reported in
full.** Run as a single detached process rather than inside the session's task
system, it took about 55 minutes per seed, 4 hours 15 minutes in total. The
estimate that prompted this deviation, 3 to 5 hours per seed, was wrong by a
factor of 3 to 5: what killed the earlier attempts was the 2 hour ceiling on a
background task, not the size of the job. The deviation was therefore
unnecessary, and it is left on the record rather than deleted. BRCA miRNA is
retained as a reported tier in its own right, so the study covers four cohort
layers instead of three.

One measurement declared in section 4 was at risk from this change: miRNA carries
no PAM50 genes, so whether the recurrent features are the PAM50 members could not
be asked of the miRNA layer. The mRNA tier completed, so it is measured and
reported after all, in section 8. Nothing else changes: five seeds, 1 to 5, the same
settings, the same metrics, the same predictions. Prediction S1 is scored on the
miRNA result, since it is a claim about the method rather than about one layer.

**2026-10-05. Two measurements added, neither registered in section 4.**

Both are reported as additions, not as registered outcomes, and no prediction is
scored on either.

1. *The last completed step, scored the same way as the recommended panel.*
   Section 4 registered the recommended panel only. Recording both separates a
   panel that moves because its contents move from one that moves because the
   recommendation switched step, which turned out to be the live question: on OV
   miRNA the recommendation chose Step 2 on seeds 1, 2 and 5 and Step 3 on seeds
   3 and 4, and those two steps differ in size by an order of magnitude.
2. *The per-step validation table the recommendation ranked on.* Recorded so the
   margin that decided a step switch can be read, rather than inferred.

The first of these also settles an open question about tier 1. Step 2 leaves 9
to 11 features on the synthetic matrix, below the `MIN_FEATURES_FOR_RFECV`
threshold of 30, so Step 3 never ran there and the recommended panel and the
last step are the same panel in both arms. The concern recorded when tier 1 was
first reported, that Arm A was scored on the recommended panel and Arm B on the
last step, therefore did not apply, and S2's comparison was like for like.

**2026-10-05. Runs repeated after a recording fault in the harness.**

The first pass recorded the recommendation under key names that do not exist, so
the winning step and its quality were stored as null on every run. The panels
themselves were never affected, since they come from `get_recommended_features()`.
The harness was corrected and every tier was run again. All ten tier 1 panels and
all five OV miRNA panels came back identical to the first pass, so the pipeline
is deterministic given its data and seed, and the repeat cost only time. The
first-pass summaries were kept until the repeat confirmed them.

## 8. Outcome

All three tiers completed and are reported in `BENCHMARKS.md` section 10, with
raw per-seed panels and the validation table behind every choice in
`results_seed_stability/`.

- **S1, the core is a minority of the panel: HOLDS** on all four cohort layers,
  at 42% of the mean panel on BRCA miRNA, 17% on BRCA mRNA, 14% on GBM miRNA and
  8% on OV miRNA. Contradicted on the synthetic tier, where the core is 83%.
- **S2, seed variation is smaller than data variation: HOLDS.** Holding the
  split fixed raises the synthetic core from 8 to 10 of the 10 planted
  features.
- **S3, what recurs is what is real: FAILS** on Arm A, the arm it was declared
  on, because single-seed precision is already 1.000 and intersecting costs
  recall. It meets its criterion on Arm B, 0.945 to 1.000 with recall
  unchanged, so intersecting seeds pays only when the split is held fixed.

Two findings the predictions did not anticipate.

**The registered metrics conflate two effects.** Jaccard and the Kuncheva index
both divide by the union, so a seed that changes the panel size from 9 to 116
scores as disagreement even when the small panel sits inside the large one. The
overlap coefficient on the same panels is 0.917 on GBM and 0.869 on OV against
Kuncheva's 0.264 and 0.244. Section 4 should have registered a size-insensitive
measure alongside, and the reporting now carries both.

**Measured at matched panel size, feature recurrence is the real limit.** Taking
the last completed step from every seed, the features appearing in at least four
of five are 12 of 29 on BRCA miRNA, 5 of 14 on GBM, 3 of 24 on OV and 8 of 70 on
BRCA mRNA, where 49 of the 70 were selected by exactly one seed. This is not an
artefact of the step choice.

It is also not specific to this method, which this document could not know when
it was written and which its first outcome section implied. The addendum
`PREREGISTRATION_SEED_STABILITY_COMPARATORS.md` measured LASSO and elastic net
under the same protocol: they recur at 23% to 58% against SelectOmics's 11% to
41%, no method exceeds 58% on any cohort layer, and SelectOmics leads both on
BRCA miRNA. The limitation is real, and what it bounds is single-seed selection
at n << p rather than this pipeline.

**The step choice is a separate, smaller finding.** The recommendation flips
between Step 2 and Step 3 on margins as small as 0.0037, which makes the size of
the delivered panel unpredictable without making its contents disagree. It is
not the cause of the feature-level instability: on BRCA mRNA the same step won
all five seeds, the panels were all 22 to 25 features, and the overlap
coefficient was still 0.381, the lowest measured.

**The declared PAM50 measurement, answered on the mRNA tier.** The recurrent
features are the PAM50 members. Of the 8 features appearing in at least four of
five seeds, 5 are PAM50 genes (ESR1, FOXA1, KRT17, MLPH, SFRP1), against 6 of
the 62 features that did not recur: 62% against 10%. The PAM50 membership of
those five was checked against the published signature. The 6-of-62 comparison
rests on a 49-name list transcribed from a secondary source and is flagged for
confirmation against Parker et al. before publication.

This bears on S3. The prediction failed on the arm it was registered on, because
synthetic precision was already 1.000, but the idea behind it holds on real
data: recurrence across seeds concentrates the established subtype genes about
six-fold. Taking the recurrent set is therefore recommended in `BENCHMARKS.md`
section 10.9, with S3's failure stated alongside rather than buried.
