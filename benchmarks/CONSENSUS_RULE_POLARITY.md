# Would deciding what to drop beat deciding what to keep?

A negative result, recorded in full because the question is a reasonable one to
ask of this package and the answer is not obvious until it is measured.

Measured 25 October 2026 on three tiers, and 1 November 2026 on a fourth,
`synthetic_interaction`, which was added to answer the first limit this
document recorded against itself. Harnesses: `consensus_rule_sweep.py` and
`consensus_rule_report.py`. Raw per-seed panels:
`results_seed_stability/consensus_rules/{synthetic,synthetic_interaction,gbm_mirna,ov_mirna}/rules_*.json`,
20 files, one per tier and seed.

Sections 1 to 4 are the first measurement and are unchanged apart from naming
the scenario they used. Section 5 is the replication, with its predictions
registered before its results were read. Sections 6 onward are rewritten over
both.

## 1. The question

Step 2 admits a feature when enough replicate models vote for it. The objection:
that rule does not always keep the right features, and it is better to keep
extra features than to drop valuable ones, so the rule should be inverted to
drop a feature only when the replicates agree to drop it.

The question carried an observation that made it worth testing rather than
dismissing. LASSO and elastic net remove features rather than admit them, and
on a fixed design matrix they are almost perfectly reproducible across seeds
(`BENCHMARKS.md` section 10.9) where SelectOmics is not. If the polarity of the
rule were the reason, inverting it would be the single highest-value change
available to this package.

## 2. The question has two senses, and they need separating

**Across replicates.** A feature is kept when at least `r` of `n` replicates
vote for it. The inversion would be: drop a feature when at least `n - r + 1`
vote against it.

**Across stages.** Step 2 runs two independent regularization stages, L1 and L2,
and intersects them, so a feature is dropped when *either* stage falls short.
The inversion would be: drop only when *both* fall short, which is the union.

These are different claims and only the second is a change to the method.

## 3. Across replicates it is an identity, not an alternative

Every feature has `votes_keep + votes_drop = n`. So "kept by at least `r` of
`n`" and "not dropped by more than `n - r` of `n`" describe the same set, at
every rung, for every feature. Inverting the polarity cannot change a single
panel.

This is asserted rather than argued. `panels_for_seed` in
`consensus_rule_sweep.py` constructs both framings at every rung of every seed
and raises if they ever differ:

    dropped = ((n_models - votes["l1"]) > n_models - r) | \
              ((n_models - votes["l2"]) > n_models - r)
    if set(names[~dropped].tolist()) != set(names[ki].tolist()):
        raise AssertionError(...)

Across 3 tiers, 5 seeds and 5 rungs, 75 checks, it has never fired.

The relaxation ladder already walks `r` from `n` down to 1
(`relax_consensus_intersection`), so the entire drop-side ladder is already
reachable from the keep side and always has been.

## 4. Across stages it is a real change, and it buys nothing

Four rules were compared on identical model fits. The replicate importances are
captured once per seed by wrapping `_run_voting_pass`, which passes its result
straight through, so the run observed is the run the package performs. Every
rule is then evaluated offline from those arrays, which is what makes a sweep
of this size cost five minutes.

| rule | keeps a feature when |
|---|---|
| `keep_int` | at least `r` votes in **every** stage (ships today) |
| `keep_uni` | at least `r` votes in **at least one** stage (consensus to drop) |
| `pool_int` | mean importance over replicates clears the percentile, both stages |
| `pool_uni` | the same, either stage |

Step 3 is off, so the object under study is the panel Step 2's rule produces.
Selection is on all rows (`select_on_all_data`), so split churn is removed and
what remains is the rule's own contribution.

### At a matched rung the inversion looks like a large win

The `synthetic` tier, which is the `omics_standard` scenario: additive signal,
10 planted features among 2000, n=100, five seeds.

| rule | rung | panel | precision | recall | F1 | agreement |
|---|---|---|---|---|---|---|
| `keep_int` | 5 of 5 | 6.6 | 1.000 | 0.660 | 0.792 | 0.780 |
| `keep_uni` | 5 of 5 | 8.8 | 1.000 | 0.880 | **0.936** | **0.897** |

Recall rises 0.220, F1 rises 0.144, agreement rises 0.117, and precision does
not move. Taken at face value that is a decisive result in the inversion's
favour.

### Paired by panel size it disappears

It is not taken at face value, because the union rule reaches that rung with a
longer panel, and in this pipeline every apparent reproducibility gain
examined so far has turned out to be a length gain in disguise: the comparator
arms of section 10.9 needed a width-matched null to interpret, and the same
confound is present here. Pairing each union cell with the intersection cell
nearest in panel size removes it.

| consensus to drop | consensus to keep | dF1 | d agreement |
|---|---|---|---|
| union 5 of 5, 8.8 features, F1 0.936 | inter 4 of 5, 8.8 features, F1 0.935 | **+0.001** | +0.013 |
| union 4 of 5, 9.8, F1 0.989 | inter 3 of 5, 10.0, F1 1.000 | **-0.011** | -0.021 |
| union 3 of 5, 10.4, F1 0.981 | inter 3 of 5, 10.0, F1 1.000 | **-0.019** | -0.038 |
| union 2 of 5, 19.0, F1 0.701 | inter 1 of 5, 18.4, F1 0.713 | **-0.012** | +0.001 |

Three of the four pairs favour the rule that ships, slightly. One is a tie
within 0.001 of F1. The largest difference in either direction is 0.019 of F1.

On both real cohorts the two rules are **exactly identical** at matched size,
because below unanimity each converges on the same reachable pool: 152 features
of 286 on GBM miRNA and 126 of 286 on OV miRNA, at agreement 1.000 under either
rule.

| | GBM miRNA | OV miRNA |
|---|---|---|
| reachable pool | 152 of 286 | 126 of 286 |
| unanimity keeps | 132.8 | 122.2 |
| what the votes remove | 13% | 3% |

The vote distribution is concentrated at the top, so the ladder has almost
nothing to discriminate. Reading it off the rung sizes: on GBM miRNA the
intersection holds 152 features at 3 of 5 votes and the same 152 at 1 of 5, so
no reachable feature received fewer than 3 votes in either stage; on OV miRNA
it holds 126 at 4 of 5 and the same 126 at 1 of 5, so none received fewer than
4. Only the step from 4 of 5 to unanimity moves anything, and it moves 13% and
3%. Whatever the stage rule is set to, it changes that much of Step 2's output
on these layers and no more.

| votes required | GBM miRNA | OV miRNA |
|---|---|---|
| 5 of 5 | 132.8 | 122.2 |
| 4 of 5 | 150.8 | 126.0 |
| 3 of 5 | 152.0 | 126.0 |
| 2 of 5 | 152.0 | 126.0 |
| 1 of 5 | 152.0 | 126.0 |

### The pooled rules are not informative here

`pool_int` and `pool_uni` were included to test a different idea: that the
churn comes from binarising each replicate's continuous importance at a
percentile before counting votes, which discards the margin by which each
decision was made. On all three tiers the percentile search settles at or near
0.0, because tree importance is exactly zero for every feature never split on
and that zero mass is 99% or more of the input (the reason is documented at
`_rank_keep_mask`). The pooled mask therefore degenerates to "some replicate
used this feature", which is the loosest rung exactly, and the pooled rows
duplicate it. The idea is untested rather than refuted, and testing it needs a
tier where the percentile is live.

## 5. The same test on a second scenario, registered in advance

Section 4 rests on one synthetic matrix, and that matrix is additive: each
planted lead feature carries a mean shift, so a filter that scores features one
at a time can see it. A result measured only there is a result about that
generator. The `omics_interaction` scenario attaches the signal the opposite
way. Features are drawn with no marginal signal and the label comes from
products of consecutive lead PAIRS, so each lead has about zero marginal
association and only the pair predicts (n=200, p=2000, 10 leads in 5 pairs, 60%
of the signal from the interaction term).

That is the regime where the original objection is most likely to be right. If
the vote threshold discards features that matter, it should discard them here,
where no single feature looks important on its own.

These four predictions were written while the sweep was running and before any
of its output was read.

**P1. The identity still holds.** The 25 new assertion checks (5 seeds times 5
rungs) do not fire.
*Fails if* any fires, which would mean the arithmetic in section 3 is wrong
rather than the mechanism being different here.

**P2. The stage rule still buys nothing at matched size.** No size-matched pair
favours consensus to drop by more than 0.05 of F1.
*Fails if* one does, which would mean the stage rule does matter once marginal
association is removed, and section 4's result is specific to the additive
generator.

**P3. The floor still overshoots.** The rung with the highest F1 holds fewer
than 15 features, and the shipped ladder lands on a looser rung than that one.
*Fails if* the best rung already holds 15 or more, which would mean the
overshoot is a property of the additive scenario's panel width rather than of
the floor.

(P3 is the prediction that turned out to have been scored against a harness
bug rather than against the package. Section 7 records what it actually
measures and what the corrected answer is.)

**P4. What is lost is lost upstream of the vote.** If recall is low here, it is
low at unanimity and at the loosest rung alike: relaxing from 5 of 5 to 1 of 5
raises recall by no more than 0.30.
*Fails if* recall climbs by more than that, which would mean the vote threshold
itself is what discards the true features, and the objection this document
answers is correct on this scenario even though it was not on the first.

P2 and P4 are the two that matter, and they are independent. P2 asks whether
the polarity of the rule is wrong. P4 asks whether the rule is the thing
throwing features away at all.

### Result

All four hold, and the second scenario is still worth having, because two of
them hold differently than the first scenario would have predicted.

| | prediction | outcome |
|---|---|---|
| P1 | the identity still holds | **holds.** 25 more checks, none fired, 100 in total |
| P2 | no pair favours dropping by more than 0.05 F1 | **holds.** Largest in the inversion's favour +0.032 |
| P3 | the floor still overshoots | **holds in letter only.** See section 7: the harness that scored it ignored `min_consensus`, and at the shipped default the overshoot does not happen |
| P4 | what is lost is lost upstream of the vote | **holds.** Recall rises 0.160 across the whole ladder |

Rung by rung, five seeds, 10 planted features in 5 pairs among 2000:

| rule | rung | panel | precision | recall | F1 | agreement |
|---|---|---|---|---|---|---|
| `keep_int` | 5 of 5 | 8.4 | 1.000 | 0.840 | 0.911 | 0.892 |
| `keep_int` | 4 of 5 | 9.8 | 0.982 | 0.960 | 0.968 | 0.936 |
| `keep_int` | 3 of 5 | 10.4 | 0.964 | 1.000 | 0.981 | 0.962 |
| `keep_int` | 2 of 5 | 12.8 | 0.799 | 1.000 | 0.884 | 0.803 |
| `keep_int` | 1 of 5 | 57.6 | 0.174 | 1.000 | 0.296 | 0.308 |
| `keep_uni` | 5 of 5 | 10.0 | **1.000** | **1.000** | **1.000** | **1.000** |
| `keep_uni` | 4 of 5 | 10.8 | 0.930 | 1.000 | 0.963 | 0.927 |
| `keep_uni` | 3 of 5 | 16.8 | 0.598 | 1.000 | 0.748 | 0.648 |
| `keep_uni` | 2 of 5 | 52.0 | 0.193 | 1.000 | 0.324 | 0.345 |
| `keep_uni` | 1 of 5 | 266.8 | 0.038 | 1.000 | 0.072 | 0.416 |

**P4 is the answer to the objection, and it is the same answer twice.** The
strict rule is not what discards the planted features. At unanimity it already
holds 84% of them at perfect precision, and walking the whole ladder down to
1 of 5 recovers the remaining 16% of recall while precision falls from 1.000 to
0.174. On the additive scenario the same descent buys 0.340 of recall for 0.441
of precision. Relaxing the vote requirement is a bad trade in both regimes, and
it is a bad trade in the same direction, which is the opposite of what a rule
that was throwing away valuable features would look like.

**P2 holds, but the sign flips, and that is the finding.** Paired by panel size:

| consensus to drop | consensus to keep | dF1 | d agreement |
|---|---|---|---|
| union 5 of 5, 10.0 features, F1 1.000 | inter 4 of 5, 9.8 features, F1 0.968 | **+0.032** | +0.064 |
| union 4 of 5, 10.8, F1 0.963 | inter 3 of 5, 10.4, F1 0.981 | **-0.018** | -0.035 |
| union 3 of 5, 16.8, F1 0.748 | inter 2 of 5, 12.8, F1 0.884 | **-0.136** | -0.155 |
| union 2 of 5, 52.0, F1 0.324 | inter 1 of 5, 57.6, F1 0.296 | **+0.027** | +0.037 |

On the additive scenario three of four pairs favoured the rule that ships. Here
two of four favour the inversion. So the inversion is not uniformly worse: it is
*steeper*. Its curve is better than the intersection's at the very top and far
worse through the middle, where the third pair loses 0.136 of F1 and 0.155 of
agreement, the largest difference in either direction across both scenarios.
A rule whose quality swings that much with where the cut lands is a worse rule
to ship by default than one that does not, independently of which one wins at
any single matched point.

**One cell is strictly better than anything the shipped rule reaches, and it
cannot be requested.** Consensus to drop at unanimity returns exactly the 10
planted features, nothing else, on all five seeds: precision 1.000, recall
1.000, agreement 1.000. The shipped rule's best is 0.964 precision at 10.4
features. That cell is not reachable through `allow_union_rung`, because the
union ladder in `relax_consensus_intersection` runs only after the intersection
loop fails to reach the floor, and here the intersection reaches it at 1 of 5
with 57.6 features. The flag is a rescue, not a choice of rule.

So the reachable comparison and the unreachable one disagree, and the reason
both come out the way they do is the floor, not the polarity.

## 6. Verdict

**Consensus to drop is not better than consensus to keep, and it should not
replace it.** Three findings, in the order they carry weight.

Across replicates the two are the same set by arithmetic, asserted 100 times
without firing. Nothing is available there to change.

Across stages the inversion is a real change and it is not an improvement. On
the additive scenario it loses three of the four size-matched pairs. On the
interaction scenario it splits them two and two, and the worst of the two it
loses is 0.136 of F1 behind, the largest gap in either direction anywhere in
the sweep. It is a steeper rule rather than a better one, ahead at the top of
its curve and well behind through the middle, which makes it the worse default
whichever end of the curve a particular dataset turns out to sit on.

And the premise behind the objection does not hold on either scenario. The
strict rule keeps most of the planted features at unanimity with perfect
precision, and relaxing it all the way to a single vote buys the rest at a
price:

| scenario | recall at 5 of 5 | recall at 1 of 5 | precision at 5 of 5 | precision at 1 of 5 |
|---|---|---|---|---|
| additive | 0.660 | 1.000 | 1.000 | 0.559 |
| interaction | 0.840 | 1.000 | 1.000 | 0.174 |

The features the consensus drops are few, and buying them back costs between
0.441 and 0.826 of precision.

One caveat on the record, because it is the one result that went the other way:
on the interaction scenario the union rule at unanimity returns exactly the ten
planted features and nothing else, on all five seeds, which no cell of the
shipped rule matches. It is not reachable through `allow_union_rung`, which
fires only after the intersection fails to fill the floor, and one cell on one
scenario is not grounds for changing a default. If a future scenario
reproduces it, this is the cell to go back to.

## 7. What the question did find, and the mistake on the way

### The mistake, first

An earlier version of this document reported that `min_features_floor` was a
live defect: that the relaxation ladder walked past a rung holding almost
exactly the planted features and landed near the bottom, costing 0.441 and
0.704 of precision on the two scenarios. **That was wrong, and the error was
mine, in the harness rather than in the package.**

`consensus_rule_report.py` reimplemented the landing rule instead of calling
it, and the reimplementation left out `min_consensus`. That parameter is not
optional. Step 2 passes `config.min_consensus` straight through whenever
`step2_role` is `terminal`, its default is 0.4, and with 5 consensus models
that stops the descent at 2 of 5. The bottom rung the document attributed to
the package is a rung no run with default settings ever reaches. The figures
described `min_consensus=None`.

The harness now calls `relax_consensus_intersection` itself and takes both the
floor and the brake from `SelectOmicsConfig`, so the landing it prints is the
landing the package produces. The lesson is the obvious one: ask the package,
do not model it.

### The corrected result

| | panel | precision | recall | F1 | agreement |
|---|---|---|---|---|---|
| additive, best rung available | 10.0 | 1.000 | 1.000 | 1.000 | 1.000 |
| additive, what the package delivers | 10.0 | 1.000 | 1.000 | 1.000 | 1.000 |
| interaction, best rung available | 10.4 | 0.964 | 1.000 | 0.981 | 0.962 |
| interaction, what the package delivers | 12.8 | 0.799 | 1.000 | 0.884 | 0.803 |

On the additive scenario the package delivers the best rung on the ladder, on
all five seeds, at perfect precision, recall and cross-seed agreement. There is
nothing to fix. On the interaction scenario it delivers one rung looser than
the best available, costing 0.164 of precision, 0.097 of F1 and 0.159 of the
Kuncheva index.

**And the mechanism is the brake, not the floor.** The outcome recorded is
`consensus_limited` on all five additive seeds and on four of five interaction
seeds: the descent stopped at 2 of 5 because `min_consensus` said so, with the
15-feature floor still unmet. The floor never got the chance to drag the panel
anywhere, which is exactly what the brake is for. The package was also saying
this at the time, in the log line that names both numbers and in the
`consensus_outcome` field, and the earlier draft of this document ignored it.

So the remaining 0.164 of precision on the interaction tier is not a defect in
how the floor is honoured. It is that 2 of 5 is one rung looser than ideal on
that scenario, and 0.4 is a default chosen across a spread of scenarios rather
than for this one. `min_consensus=0.6` would stop at 3 of 5 and deliver the
best rung there too. That is a setting to reach for when a run reports
`consensus_limited` with a panel longer than the biology expected, not a bug.

### The floor rule was still worth changing

One real weakness survives the correction. The ladder stopped at the first
rung at or above the floor, with no bound on how far above: rung sizes are
whatever the votes produce, so a floor falling in a gap could be overshot
without limit. Measured with the brake off, a floor of 15 landed on a rung of
57 on the interaction scenario, where the rung above it held 12.

`relax_consensus_intersection` now takes the rung NEAREST the floor instead,
with the shortfall bounded at half the floor and a tie going to the rung that
meets it, and reports `floor_nearest` when it stops short by design. Measured
with the brake off this raises precision by 0.117 and 0.539 on the two
scenarios. Measured at the shipped defaults it changes nothing at all, on any
of the four tiers, because the brake binds first.

That is the honest summary of the change: it is a correctness fix for
`min_consensus=None` and for low brake settings, it is covered by tests, and
it has no effect on a default run. It is not the large win the earlier draft
of this document would have claimed for it.

## 8. Limits

- Two synthetic scenarios carry planted truth, and they disagree about the sign
  of the stage-rule difference while agreeing about its size. A third would
  settle whether the additive result or the interaction result is the
  exception, and neither is yet grounds for a change of default.
- **The size-matched comparison of section 4 is available under XGBoost and
  random forests only.** Both synthetic scenarios were re-run under random
  forests, logistic regression and support vector machines, and under the two
  linear models the union ladder is flat: the same 582 or 639 features of 2000
  at every rung from unanimity to one vote, because an L1 stage that selects
  almost everything satisfies the union on its own at every level. The nearest
  intersection rung is then between 86% and 99% away from every union rung, so
  no pair can be formed at any tolerance. The polarity result is untestable
  under those two rather than refuted by them, which is a limit of the
  comparison: where the union ladder carries no agreement information there is
  nothing to compare it against. `ALGORITHM_VERIFICATION.md` has the full
  matrix, including a label defect this exposed and the fact that the feature
  floor fix does change a default run under random forests and support vector
  machines even though it changes nothing under XGBoost.
- Both are 10 planted features among 2000, which is narrower than the default
  floor. A scenario with more true features than the floor would test the other
  side of it and has not been run.
- Every landing figure here is for the shipped defaults, `min_features_floor=15`
  and `min_consensus=0.4`, at 5 consensus models. The brake's stopping point
  moves with the model count: at 10 models 0.4 stops at 4 of 10, which is a
  looser rung in proportion, and none of this has been measured there.
- The real cohorts have no ground truth, so only reproducibility is comparable
  there, and there the two rules are identical.
- Five seeds per tier. Agreement figures carry the delete-one interval of
  section 10.2; the precision, recall and F1 figures are means over seeds
  without one.
- Step 3 is off throughout. On the real cohorts Step 2 is a wide prefilter and
  Step 3 produces the delivered panel, so these results describe the prefilter
  on those layers, not the panel a user receives.
- The pooled variant is untested for the reason in section 4. The interaction
  scenario did not rescue it: its percentile settles at or near 0.0 too, and
  `pool_int` duplicates the loosest rung there exactly, as it does elsewhere.
  Nor did the other three algorithms: checked set by set, `pool_int` is
  identical to the one-vote intersection rung on all 10 tiers and all 5 seeds,
  so its degeneracy is not an XGBoost artefact.

## 9. Reproducing

```bash
# from package/benchmarks/, about ten minutes in total
python consensus_rule_sweep.py --tier synthetic
python consensus_rule_sweep.py --tier synthetic_interaction
python consensus_rule_sweep.py --tier gbm_mirna
python consensus_rule_sweep.py --tier ov_mirna
python consensus_rule_report.py
```

For the algorithm matrix of `ALGORITHM_VERIFICATION.md`, add `--algorithm RF`,
`--algorithm LR` or `--algorithm SVM` to either synthetic tier; results land in
a separate directory per algorithm so the XGBoost evidence is not overwritten.


The report prints the full rule by rung table with intervals and width-matched
nulls, then the size-matched comparison of section 4, then the landing
comparison of section 7. The landing is assembled seed by seed rather than read
off one rung, because on the interaction scenario the seeds do not all land on
the same rung and no single rung describes what ships.

A seed already on disk is skipped, so an interrupted sweep costs at most the
seed in flight. The `data.csv` in each tier directory is rebuilt by the harness
and is not itself evidence; the `rules_*.json` files are.
