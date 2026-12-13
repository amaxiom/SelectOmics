# SelectOmics - Benchmark Results

*Synthetic-benchmark suite, omics-regime edition (schema v2.0), SelectOmics 0.7.0.
Generated from `benchmark_synthetic.py` under the pre-registered protocol in
`BENCHMARK_SPEC`. Every number on this page comes from a single run of that
protocol: 13 scenarios, 5 seeds, 615 trials, 92.7 minutes wall clock.*

*The version stamp is the version the SYNTHETIC runs were made under, and is
left as recorded rather than advanced with the package. 0.7.1 changed no
selection behaviour: it bumped the version, removed dead code, and fixed the
error wrapping for corrupt Parquet and Feather files. The numbers below
therefore still describe the shipped selector.*

*Section 5, the real-data LGG results, was re-run on 2026-09-21 under 0.7.1
against the pinned MLOmics revision that the examples now fetch. The synthetic
sections were not re-run: they are generated from a known model rather than
from MLOmics, so the data move does not touch them.*

---

## TL;DR

**SelectOmics returns by far the shortest and cleanest feature panel of any
method tested, and it does so at competitive downstream AUC. It is the most
reproducible on synthetic data but not on real data. It is not the most
sensitive method, and it is slow.**

- **Ground-truth recovery: first, and not narrowly.** Mean F1 **0.804** against
  0.577 for the next-best (SHAP) and 0.548 for LASSO. Wins 6 of 10
  signal-bearing development scenarios.
- **Precision is the shape of the win under the default classifier: 0.970.**
  Against 0.555 (SHAP), 0.501 (LASSO), 0.232 (ElasticNet). When SelectOmics
  returns a feature, it is almost always a real one. Read "under the default
  classifier" strictly: every figure in this section is `algorithm="XGB"`, and
  precision is the one that does not survive the change. On these same ten
  scenarios `"RF"` reaches a higher F1, 0.830, by the opposite route:
  precision 0.748 at recall 0.967 on a panel of 14.4.
  `ALGORITHM_VERIFICATION.md` section 8 has all four, and reconciles these
  development-split means with the pooled figures quoted there.
- **Recall is the price: 0.730.** LASSO reaches 0.893 and ElasticNet 1.000. It
  finds fewer of the true features and almost nothing false.
- **Most reproducible on synthetic data: Kuncheva 0.690** against 0.420 for
  the next-best. The same features come back across seeds. **This does not
  transfer to real data**: on TCGA lower-grade glioma, ElasticNet and LASSO
  return more consistent panels on every layer (section 5.3). Quote it with
  that qualifier or not at all. Equalising the protocol does not rescue it:
  given the same rows with no split held back from either side, the two
  comparators reach 0.99 to 1.00 agreement against SelectOmics's 0.81 to 0.84,
  because a convex penalised fit on a fixed design has one optimum (section
  10.9). One setting, `select_on_all_data=True`, buys much of the gap back on
  SelectOmics's own baseline and does not close it against them.
- **Most parsimonious quality method: 8.2 features** at a reduction ratio of
  0.991, against 33 (SHAP), 38 (LASSO) and 126 (ElasticNet).
- **It does not invent signal.** On a null control with no informative features
  at all, it returns **5.8** false positives against 53.6 (LASSO), 66.8 (SHAP),
  180.0 (ElasticNet) and 531.8 (RF importance).
- **It holds up on the held-out target regime.** On `omics_ultra_sparse`
  (n=100, p=10 000, 0.1 % signal), run once: **F1 0.826** against 0.617 (SHAP)
  and 0.194 (LASSO).
- **It loses where it says it will.** On the two adversarial scenarios, which
  are large-n, low-p, dense-signal regimes it does not target, ElasticNet takes
  both (1.000 against 0.600 and 0.858).
- **Recall can be bought back, at a price.** `allow_union_rung=True` moves
  recall 0.844 to 0.897 and precision 0.902 to 0.726, and is a loss in the
  sparse high-p regime (section 7.3).
- **The recommendation generalises.** Under nested CV on 3 real cohorts and
  3 synthetic sets, the recommended panel was 14x to 540x smaller than the
  full feature set at a held-out AUC within 0.011 of it (section 8).
- **On all three narrow layers tested the short panel was an artefact of how the
  steps were scored.** Panels are ranked on the samples their features were
  selected from, which flatters the most aggressively selected one. Scored
  instead on held-out folds, Step 2 beat Step 3 on **14 of 15** GBM, OV and BRCA
  miRNA runs by a mean of 0.044 AUC, and the step choice stopped moving with the
  seed. `enable_holdout_ranking=True` is the fix and it costs the parsimony: 93
  to 192 features instead of 5 to 19 (section 10.7).
- **It is slow: 96.9 s per trial** against 0.8 s (SHAP) and 3.5 s (LASSO).

> **One line:** choose SelectOmics when a short, defensible panel is the
> deliverable and p is large. Do not choose it to get a *reproducible* panel:
> the synthetic stability lead does not transfer to real cohorts, so report the
> seed, prefer the recurrent set over a single run, and on any layer narrow
> enough for Step 3 to run, check the short panel against Step 2's output
> before trusting it. Do not choose it at all when sensitivity is the objective,
> when the data is large-n and low-dimensional, or when runtime is binding.

---

## 1. What was measured

Three pre-declared primary axes, locked in `BENCHMARK_SPEC` before the first
run. Changing them after seeing results would be p-hacking.

| Axis | Metric | Question |
|------|--------|----------|
| Ground-truth recovery | **F1** (plus precision / recall / Jaccard) | Did it find the features actually built into the data? |
| Stability | **Kuncheva Index**, in [-1, 1] | Does it pick the same features across seeds? |
| Downstream performance | **test AUC** | Do the selected features predict on a held-out split, using a fresh XGBoost model? |

Secondary: `n_selected`, `reduction_ratio`, `mean_feature_corr`, wall-clock
seconds. Statistics: **Friedman** omnibus, then pairwise **Wilcoxon
signed-rank** against SelectOmics, paired by scenario x seed, **Holm-Bonferroni**
corrected, with **Cliff's delta** for effect size. alpha = 0.05.

**Every method runs at its own library defaults.** SelectOmics is not tuned to
these scenarios, so nothing else is either. This is a comparison of defaults,
which is the comparison the page claims to make. Earlier editions gave some
comparators tuned operating points and are not comparable to this one.

**The point estimates in this document carry no confidence intervals, and that
is a property of when they were measured rather than a position on whether they
should.** The package now reports a 95% interval beside every held-out metric,
obtained by resampling the test rows with the fitted model held fixed
(`metric_ci_bootstrap`, on by default). Every table below predates that change
and regenerating them is days of compute, so they are left as measured. Two
consequences for reading them. A single held-out AUC on 130 or so test samples
carries an interval roughly 0.05 wide, which is larger than most of the
between-method gaps reported in section 5, so those gaps should not be read as
separating the methods. And where this document does quantify uncertainty it
does so by repetition instead, across seeds in section 10 and across folds
elsewhere, which answers a different and usually more useful question than a
single run's interval would.

### Scenarios

| Split | Scenario | n | p | informative | rho | Notes |
|-------|----------|---|---|-------------|-----|-------|
| dev | `omics_standard` | 100 | 2 000 | 10 (0.5 %) | 0.70 | balanced base case |
| dev | `omics_tiny_n` | 50 | 500 | 10 (2 %) | 0.70 | smallest sample |
| dev | `omics_high_dim` | 100 | 5 000 | 5 (0.1 %) | 0.80 | very sparse signal |
| dev | `omics_imbalanced` | 200 | 1 000 | 15 (1.5 %) | 0.70 | 85/15 class split |
| dev | `omics_genomics` | 200 | 10 000 | 10 (0.1 %) | 0.70 | genomics-scale p |
| dev | `adversarial_easy` | 500 | 200 | 20 (10 %) | 0.10 | **LASSO regime, SO not expected to win** |
| dev | `omics_lowcorr` | 100 | 2 000 | 10 (0.5 %) | 0.10 | `omics_standard` at low correlation |
| dev | `omics_imbalanced_std` | 100 | 2 000 | 10 (0.5 %) | 0.70 | `omics_standard` at 85/15 |
| dev | `null_control` | 100 | 2 000 | **0** | 0.70 | no signal; read on `n_selected` |
| dev | `omics_interaction` | 200 | 2 000 | 10 in 5 pairs | 0.70 | 60 % of signal in interactions |
| dev | `omics_multiclass` | 200 | 2 000 | 12 (0.6 %) | 0.70 | 4 balanced classes, macro-OVR |
| **holdout** | `omics_ultra_sparse` | 100 | 10 000 | 10 (0.1 %) | 0.75 | run once, SO target regime |
| **holdout** | `adversarial_large_n` | 800 | 300 | 30 (10 %) | 0.10 | run once, large-n LASSO regime |

The adversarial scenarios are included on purpose: they test whether the
benchmark is honest, not whether SelectOmics wins. Holdout scenarios were set
aside before any development result was inspected and run exactly once.

### Scenarios added in 0.7.0

Five were added **before** the 0.7.0 run and declared in `BENCHMARK_SPEC` at the
same time, from design gaps in the original six rather than from any result:

- **Five factors moved at once** between the omics scenarios and
  `adversarial_easy` (rho 0.70 against 0.10, n/p 0.05 against 2.5, block 20
  against 10, signal 1.0 against 2.0, density 0.5 % against 10 %), so
  "SelectOmics loses on adversarial" could not be attributed to any one of
  them. `omics_lowcorr` and `omics_imbalanced_std` each change exactly one
  factor from `omics_standard`. **This paid off: see §2.1.**
- **No null control.** Nothing measured what a method does when there is
  nothing to find.
- **Every scenario was linear-additive**, the model a sparse linear method
  assumes, so the suite could not show a method winning on non-linear
  structure. A *pure* interaction was tried first and rejected: if no single
  feature's distribution differs by class, no method that scores features one
  at a time can find it, and every method scored at or near zero regardless of
  n, p or signal strength. A scenario everything ties on measures nothing. The
  shipped scenario mixes a main effect with the interaction.
- **Every scenario was binary**, while the flagship examples are multiclass and
  the whole metric stack is macro one-vs-rest.

The original eight scenarios are byte-for-byte unchanged: their generated
matrices were checksummed before and after the generator was extended.

---

## 2. Method comparison, development scenarios

Means over the 10 signal-bearing development scenarios x 5 seeds.
`null_control` is excluded here because F1 is undefined with no true positives;
it has its own section (§2.5).

### 2.1 Ground-truth recovery (F1), *primary*

| Method | F1 | sd | Precision | Recall | Kuncheva | test AUC | n selected | s/trial |
|--------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| **SelectOmics** | **0.804** | 0.162 | **0.970** | 0.730 | **0.690** | 0.987 | **8.2** | 96.9 |
| SHAP | 0.577 | 0.228 | 0.555 | 0.816 | 0.391 | 0.991 | 33.2 | 0.8 |
| LASSO | 0.548 | 0.261 | 0.501 | 0.893 | 0.404 | 0.990 | 37.7 | 3.5 |
| RFECV | 0.423 | 0.202 | 0.428 | 0.747 | 0.420 | 0.990 | 36.6 | 11.1 |
| ElasticNet | 0.302 | 0.307 | 0.232 | **1.000** | 0.227 | 0.991 | 126.2 | 3.1 |
| PermImportance | 0.190 | 0.151 | 0.770 | 0.113 | 0.150 | 0.882 | 1.2 | 16.3 |
| RF_Importance | 0.152 | 0.287 | 0.127 | 0.989 | 0.119 | 0.990 | 459.8 | 0.4 |
| VarCorr_Baseline | 0.051 | 0.097 | 0.029 | 0.723 | 0.010 | 0.977 | 1333.9 | 0.9 |

Per scenario:

| Scenario | SelectOmics | SHAP | LASSO | RFECV | ElasticNet | winner |
|---|---:|---:|---:|---:|---:|---|
| `omics_genomics` | **0.979** | 0.653 | 0.128 | 0.182 | 0.068 | SelectOmics |
| `omics_interaction` | **0.957** | 0.634 | 0.393 | 0.627 | 0.130 | SelectOmics |
| `omics_high_dim` | **0.941** | 0.388 | 0.200 | 0.175 | 0.060 | SelectOmics |
| `omics_lowcorr` | **0.885** | 0.668 | 0.645 | 0.587 | 0.201 | SelectOmics |
| `omics_standard` | **0.858** | 0.717 | 0.664 | 0.560 | 0.180 | SelectOmics |
| `omics_multiclass` | **0.826** | 0.120 | 0.407 | 0.196 | 0.082 | SelectOmics |
| `omics_imbalanced` | 0.806 | 0.662 | **0.883** | 0.555 | 0.358 | LASSO |
| `omics_tiny_n` | 0.623 | 0.563 | 0.744 | 0.560 | **0.746** | ElasticNet |
| `adversarial_easy` | 0.600 | 0.727 | 0.888 | 0.336 | **1.000** | ElasticNet |
| `omics_imbalanced_std` | 0.566 | **0.636** | 0.531 | 0.453 | 0.193 | SHAP |

**Six wins of ten, and the margins are large where it wins.** On the three
sparsest, widest scenarios (`omics_genomics`, `omics_high_dim`,
`omics_ultra_sparse` in holdout) it is between 0.29 and 0.74 F1 ahead of every
comparator. That is the regime the package targets.

**The de-confounding worked, and gave a clean answer.** `omics_lowcorr` is
`omics_standard` with block correlation dropped from 0.70 to 0.10 and nothing
else changed. SelectOmics **wins** it (0.885). On `adversarial_easy`, which is
also rho = 0.10 but additionally large-n, low-p and dense-signal, it loses
badly (0.600 against 1.000). **Low correlation is therefore not what beats it.**
The n/p and signal-density regime is. That question was unanswerable with the
original six scenarios, where the two factors always moved together.

**`omics_multiclass` is the widest margin in the table**: 0.826 against SHAP's
0.120. Multiclass is the flagship use case (the bundled GBM and OV examples are
4- and 5-class) and had no synthetic coverage before 0.7.0.

### 2.2 Downstream AUC, *primary*

Every method except PermImportance lands between 0.977 and 0.991, with
SelectOmics at 0.987. **This axis does not separate the methods.** With signal
this concentrated, any reasonable subset predicts well, and a method returning
460 features scores the same as one returning 8. Read AUC as a floor check that
selection did not destroy predictive content, not as a ranking.

### 2.3 Stability (Kuncheva), *primary*

**SelectOmics 0.690**, then RFECV 0.420, LASSO 0.404, SHAP 0.391, ElasticNet
0.227. A 64 % lead over the next-best.

This is the axis that most directly supports the package's stated purpose. The
same panel comes back when the seed changes, which is what makes a result
citable rather than an artefact of one fit.

### 2.4 Parsimony

Mean 8.2 features at reduction ratio 0.991, the shortest of any method that is
not degenerate. PermImportance returns 1.2 features, but at F1 0.190: it is
short because it finds almost nothing, not because it is selective.

| Scenario | p | SelectOmics | SHAP | LASSO | ElasticNet | RF_Importance |
|---|---:|---:|---:|---:|---:|---:|
| `omics_genomics` | 10 000 | **10** | 21 | 147 | 283 | 1105 |
| `omics_high_dim` | 5 000 | **5** | 19 | 46 | 162 | 608 |
| `omics_multiclass` | 2 000 | **15** | 191 | 48 | 280 | 738 |
| `omics_standard` | 2 000 | **8** | 14 | 20 | 101 | 434 |

### 2.5 Null control: does the method invent signal?

`null_control` has **no informative features**. Every selected feature is a
false positive. F1 is undefined and reported as NaN by design; the metric here
is `n_selected`.

| Method | mean | min | max |
|---|---:|---:|---:|
| PermImportance | **0.0** | 0 | 0 |
| **SelectOmics** | **5.8** | 1 | 15 |
| LASSO | 53.6 | 45 | 59 |
| SHAP | 66.8 | 61 | 77 |
| RFECV | 68.0 | 20 | 100 |
| ElasticNet | 180.0 | 173 | 184 |
| RF_Importance | 531.8 | 519 | 556 |
| VarCorr_Baseline | 1000.0 | 1000 | 1000 |

Second only to PermImportance, which returns nothing anywhere. LASSO returns 54
features from pure noise; ElasticNet returns 180.

**One caveat worth stating.** The range is 1 to 15, and 15 is exactly
`min_features_floor`. On some seeds the floor forces a full panel out of noise.
The consensus ceiling usually caps the result well below the floor, but not
always, and a run on genuinely signal-free data can return a full-size panel
with an agreement label attached. Read `consensus_outcome` and the Step 0
reference AUC before trusting any panel.

### 2.6 Statistical tests

**Friedman** across the 8 core methods, paired by scenario x seed
(n = 50 blocks): chi-squared = 217.1, p = 2.8e-43.

Pairwise **Wilcoxon signed-rank** against SelectOmics, Holm-Bonferroni corrected:

| Comparison | p (Holm) | Cliff's delta | Verdict |
|---|---:|---:|---|
| vs VarCorr_Baseline | < 1e-5 | +1.000 | SelectOmics better |
| vs PermImportance | < 1e-5 | +0.986 | SelectOmics better |
| vs RFECV | < 1e-5 | +0.840 | SelectOmics better |
| vs RF_Importance | < 1e-5 | +0.817 | SelectOmics better |
| vs ElasticNet | < 1e-4 | +0.742 | SelectOmics better |
| vs SHAP | 0.00004 | +0.589 | SelectOmics better |
| vs LASSO | 0.00007 | +0.580 | SelectOmics better |

Every comparison survives correction, including against LASSO and SHAP.

---

## 3. Holdout evaluation (run once)

Set aside before any development result was inspected, run exactly once.

| Scenario | SelectOmics | SHAP | LASSO | RFECV | ElasticNet | RF_Imp |
|---|---:|---:|---:|---:|---:|---:|
| `omics_ultra_sparse` (n=100, p=10 000, 0.1 %) | **0.826** | 0.617 | 0.194 | 0.156 | 0.081 | 0.032 |
| `adversarial_large_n` (n=800, p=300, 10 %) | 0.858 | 0.863 | 0.912 | 0.438 | **1.000** | 1.000 |

Panel sizes: on `omics_ultra_sparse`, SelectOmics returns **7** features against
17 (SHAP), 94 (LASSO), 238 (ElasticNet) and 586 (RF importance).

**`omics_ultra_sparse` is the result that matters.** It is the target regime,
it was run once under a locked protocol, and SelectOmics wins it by 0.21 F1
over the next-best while returning a panel a third the size.

**`adversarial_large_n` behaves exactly as predicted.** The protocol declared in
advance that SelectOmics was not expected to win the adversarial scenarios, and
it did not. Predicting your own loss and then losing is what makes the win on
the other holdout credible.

---

## 4. The regime the package actually claims

Sections 2 and 3 average over everything, including two adversarial scenarios
the package explicitly does not target. Cutting to the claimed regime, small n
and large p, sharpens the result considerably.

### 4.1 Target regime (n <= 200, p >= 500, n/p <= 0.5)

10 scenarios, 400 trials.

| Method | F1 | Precision | Recall | Kuncheva | n selected |
|--------|-----:|-----:|-----:|-----:|-----:|
| **SelectOmics** | **0.827** | **0.968** | 0.759 | **0.719** | **8.1** |
| SHAP | 0.566 | 0.504 | 0.833 | 0.381 | 33.6 |
| LASSO | 0.479 | 0.412 | 0.913 | 0.336 | 45.5 |
| RFECV | 0.405 | 0.352 | 0.812 | 0.482 | 46.1 |
| ElasticNet | 0.210 | 0.136 | **1.000** | 0.131 | 148.0 |
| PermImportance | 0.182 | 0.750 | 0.107 | 0.142 | 1.0 |
| RF_Importance | 0.055 | 0.029 | 0.986 | 0.022 | 516.5 |

**+0.261 F1 over the next-best.** Every pairwise Wilcoxon is p < 1e-6 after Holm
correction, with Cliff's delta from +0.754 (SHAP) to +1.000 (RF importance).
A delta of +0.757 against LASSO means SelectOmics wins roughly 88 % of all
paired comparisons.

### 4.2 Very large p (p >= 5000), the sharpest cut

3 scenarios, 120 trials: `omics_high_dim`, `omics_genomics`,
`omics_ultra_sparse`.

| Method | F1 | Precision | Recall | Kuncheva | n selected |
|--------|-----:|-----:|-----:|-----:|-----:|
| **SelectOmics** | **0.915** | **0.970** | 0.880 | **0.838** | **7.4** |
| SHAP | 0.553 | 0.411 | 0.913 | 0.371 | 18.8 |
| PermImportance | 0.250 | 0.867 | 0.153 | 0.167 | 1.1 |
| LASSO | 0.174 | 0.096 | 1.000 | 0.098 | 95.6 |
| RFECV | 0.171 | 0.094 | 0.940 | 0.740 | 83.3 |
| ElasticNet | 0.070 | 0.036 | 1.000 | 0.037 | 227.6 |
| RF_Importance | 0.022 | 0.011 | 0.980 | 0.010 | 766.5 |

Per scenario:

| p | Scenario | SelectOmics | SHAP | LASSO | ElasticNet |
|---:|---|---:|---:|---:|---:|
| 5 000 | `omics_high_dim` | **0.941** | 0.388 | 0.200 | 0.060 |
| 10 000 | `omics_genomics` | **0.979** | 0.653 | 0.128 | 0.068 |
| 10 000 | `omics_ultra_sparse` *(holdout)* | **0.826** | 0.617 | 0.194 | 0.081 |

**The advantage grows with p**: 0.804 across all scenarios, 0.827 in the target
regime, 0.915 at p >= 5000. Five times LASSO's score at p = 10 000.

The precision column explains it. At p = 10 000, LASSO returns 96 features at
precision 0.096, so roughly 9 of its 96 are real. ElasticNet returns 228 at
precision 0.036. SelectOmics returns 7 at precision 0.970 with recall 0.880.

### 4.3 Outside the regime (n > p)

| Method | F1 | Precision | Recall |
|--------|-----:|-----:|-----:|
| ElasticNet | **1.000** | 1.000 | 1.000 |
| RF_Importance | 0.997 | 1.000 | 0.995 |
| LASSO | 0.900 | 1.000 | 0.820 |
| SHAP | 0.795 | 1.000 | 0.705 |
| **SelectOmics** | 0.729 | 1.000 | 0.592 |

Fifth of eight. Recall falls to 0.592 while precision stays at 1.000: the same
conservatism that wins at p = 10 000 costs it here, where there is plenty of
data and nothing to be cautious about.

**This is the shape of an honest result.** The package wins where it claims to,
by margins that grow with the thing it was built for, and loses where it says
it will.

---

## 5. Real data: three TCGA cohorts

Synthetic data is generated from a known model, so ground-truth recovery is
measurable but the model is ours. The LGG benchmark removes that: real
expression, methylation, miRNA and CNV matrices, 10 folds
(5-fold x 2 repeats), same eight methods at library defaults. There is no
ground truth, so F1 against a true feature set is unavailable and the axes are
downstream AUC, stability across folds, and panel size.

400 trials: 5 layers x 8 methods x 10 folds, complete.

**All of it is the default classifier.** `benchmark_lgg.py` takes no
`--algorithm` and passes none, so every SelectOmics row in this section is
`"XGB"`, as in section 2. The classifier sweep that section 8 of
`ALGORITHM_VERIFICATION.md` runs on synthetic data has no counterpart here: the
real-data arm run under all four, its section 7, measures step widths and the
recommendation rather than a comparison against LASSO or SHAP. Whether the
parsimony result below holds under random forests or logistic regression on
real cohorts is not measured.

*Re-run on 2026-09-21 against the pinned MLOmics revision the examples now
fetch, replacing an earlier run on copies committed to this repository. The
labels are byte-identical and the shared values identical; upstream carries a
few features fewer per layer, mostly all-zero constants. Every conclusion below
survived the change. What moved is recorded in each subsection.*

### 5.1 Downstream AUC: nobody separates

| Layer | p | best method | best AUC | SelectOmics AUC | SO rank |
|---|---:|---|---:|---:|---:|
| mRNA | 11 343 | VarCorr_Baseline | 0.9885 | 0.9866 | 7 / 8 |
| Methy | 11 189 | ElasticNet | 0.5404 | 0.5081 | 7 / 8 |
| miRNA | 286 | SHAP | 0.9805 | 0.9714 | 7 / 8 |
| CNV | 11 203 | ElasticNet | 0.9834 | 0.9714 | 7 / 8 |
| merged | 34 021 | VarCorr_Baseline | 0.9891 | **0.9885** | **2 / 8** |

**SelectOmics does not lead on AUC on any layer.** But the spread is tiny: on
mRNA the top seven methods lie between 0.9866 and 0.9885, and `VarCorr_Baseline`
takes the layer while selecting **5 525** features. On this data, doing almost
nothing predicts as well as anything. AUC is a floor check here, not a ranking.

**Methylation defeats every method.** Best AUC 0.540, essentially chance. No
method finds signal, so the layer discriminates nothing, and the ranking within
it is noise.

*Changed on re-run:* the layer where SelectOmics places second moved from CNV
to merged, which is the layer the package is actually built for. On merged it
now concedes 0.0006 AUC to a baseline that selects 11 199 features.

### 5.2 Parsimony: the clear win

| Layer | p | SelectOmics | SHAP | LASSO | ElasticNet | RF_Imp | VarCorr |
|---|---:|---:|---:|---:|---:|---:|---:|
| mRNA | 11 343 | **18** | 108 | 408 | 718 | 894 | 5 525 |
| Methy | 11 189 | **16** | 561 | 233 | 567 | 2 288 | 5 407 |
| miRNA | 286 | **20** | 45 | 42 | 62 | 88 | 132 |
| CNV | 11 203 | **19** | 120 | 293 | 830 | 680 | 303 |
| merged | 34 021 | **18** | 90 | 559 | 1 049 | 615 | 11 199 |

**18 features from 34 021** on the integrated matrix, at AUC 0.9885 against the
best 0.9891. A 0.0006 AUC concession for a panel 31 times shorter than LASSO's.
This is the result the package exists to produce, and real data confirms it.

The shortest panel on every layer, with one caveat that matters for reading the
table: `PermImportance` returns a single feature on miRNA and CNV, at AUC 0.746
and 0.806. It is shorter and it is useless. SelectOmics is the most parsimonious
method that still works, which is the claim, and the AUC column is what
distinguishes the two cases.

A second caveat applies to the miRNA row and not to the others. On all three
other 286-feature miRNA layers measured, GBM, OV and BRCA, a panel of this
length comes from Step 3 cutting Step 2's output further, and that further cut
loses 0.044 mean held-out AUC on 14 of 15 runs when the two are scored on
samples that did not select them (section 10.7). The LGG miRNA panel here is the
one narrow-layer panel not under that suspicion, since section 8's nested CV puts
its Step 3 panel 0.003 *above* using all features where GBM's and OV's are 0.011
below, but that is indirect evidence and it was not retested. A 20-feature panel
from a narrow layer should be checked against its own Step 2 output on held-out
samples, not assumed.

### 5.3 Stability: the synthetic result does not transfer

| Layer | SelectOmics | ElasticNet | LASSO | VarCorr | RFECV |
|---|---:|---:|---:|---:|---:|
| mRNA | 0.552 | 0.640 | **0.646** | 0.714 | 0.265 |
| Methy | 0.072 | **0.509** | 0.439 | 0.959 | 0.048 |
| miRNA | 0.458 | **0.685** | 0.631 | 0.884 | 0.497 |
| CNV | 0.229 | **0.659** | 0.542 | 0.478 | 0.357 |
| merged | 0.541 | 0.651 | **0.638** | 0.959 | 0.720 |

**This contradicts the synthetic finding and is the most important caveat on
this page.** On synthetic data SelectOmics led stability outright (Kuncheva
0.690 against 0.420 next-best). On real data it is mid-table, beaten by
ElasticNet and LASSO on every layer.

`VarCorr_Baseline` scores highest of all, which shows what the metric rewards:
selecting nearly everything is perfectly reproducible and useless. Read the
stability column alongside `n_selected`, never alone.

The honest reading is that the synthetic stability advantage is a property of
data generated from a sparse known model, and does not survive contact with
real correlated omics. Parsimony does survive; stability does not.

*Unchanged on re-run:* still beaten by ElasticNet and LASSO on all five layers.
Methylation got worse, 0.118 to 0.072, on a layer where no method finds signal
and the features being compared are therefore arbitrary.

### 5.4 Cost on real data

Mean seconds per fold:

| Layer | SelectOmics | LASSO | ElasticNet | SHAP | RF_Imp |
|---|---:|---:|---:|---:|---:|
| mRNA | 1 340 | 75 | 79 | 7.9 | 0.2 |
| CNV | 1 360 | 69 | 54 | 15.0 | 0.2 |
| Methy | 2 473 | 71 | 67 | 26.8 | 0.3 |
| miRNA | 132 | 0.8 | 0.6 | 0.2 | 0.1 |
| merged | **6 828** | 239 | 247 | 31.8 | 0.4 |

Nearly two hours per fold on the 34k integrated matrix, 29x LASSO and 17 000x
RF importance.

*Changed on re-run, and not in the direction the rest of this page moved.* The
single layers roughly doubled: mRNA 574 to 1 340, Methy 1 034 to 2 473, CNV 910
to 1 360, while merged fell slightly. The example notebooks got markedly faster
on the same data change, so this is not a general speed-up or slow-down.

**The cause is not established.** Step 3's entry gate was the obvious
candidate, since a layer whose Step 2 output lands near 30 features can flip
between skipping the most expensive step and running it. The panel sizes argue
against it: they barely moved (17 to 18, 16 to 16, 24 to 20, 20 to 19, 18 to
18), which is not what a step appearing or disappearing looks like. The
benchmark does not log step activity, so it could not be checked directly.

The comparison also carries a confound the rest of this page does not: the
earlier timings were measured weeks earlier under an older package version,
whereas every other table here was re-run head to head. Treat the doubling as
measured but unexplained, and the ratios against other methods, which were
measured in the same run, as the reliable part.

### 5.5 COAD and BRCA: the same shape, larger AUC gaps

The LGG benchmark above is one cohort, so it cannot tell a property of the
method from a property of that cohort. Two more MLOmics classification cohorts
were added under a protocol registered in advance,
`PREREGISTRATION_COAD_BRCA.md`: **COAD**, 260 samples in 4 unbalanced classes
(174/48/34/4), and **BRCA**, 671 samples in 5 PAM50 subtypes. Same eight
methods, same 10 folds, same layers, 400 trials each.

**COAD**

| Layer | Best method | Best AUC | Its n | SO AUC | SO n | SO rank | Gap | SO Kuncheva | Best Kuncheva |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| mRNA | ElasticNet | 0.9319 | 1,630 | 0.9017 | 20 | 8 / 8 | 0.0302 | 0.351 | 0.472 (ElasticNet) |
| Methy | SHAP | 0.8740 | 285 | 0.8139 | 21 | 7 / 8 | 0.0601 | 0.225 | 0.456 (ElasticNet) |
| miRNA | RF_Importance | 0.8470 | 90 | 0.7946 | 14 | 7 / 8 | 0.0524 | 0.393 | 0.445 (ElasticNet) |
| CNV | VarCorr_Baseline | 0.8795 | 867 | 0.8274 | 22 | 8 / 8 | 0.0521 | 0.127 | 0.448 (LASSO) |
| merged | RF_Importance | 0.9428 | 1,391 | 0.9324 | 19 | **3 / 8** | **0.0104** | 0.245 | 0.447 (ElasticNet) |

**BRCA**

| Layer | Best method | Best AUC | Its n | SO AUC | SO n | SO rank | Gap | SO Kuncheva | Best Kuncheva |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| mRNA | ElasticNet | 0.9694 | 2,634 | 0.9584 | 19 | 7 / 8 | **0.0110** | 0.430 | 0.507 (ElasticNet) |
| Methy | LASSO | 0.9343 | 2,518 | 0.8838 | 19 | 8 / 8 | 0.0505 | 0.239 | 0.572 (ElasticNet) |
| miRNA | LASSO | 0.9339 | 109 | 0.9005 | 13 | 7 / 8 | 0.0334 | 0.617 | 0.704 (RF_Importance) |
| CNV | SHAP | 0.8806 | 1,081 | 0.8248 | 8 | 8 / 8 | 0.0558 | 0.183 | 0.466 (ElasticNet) |
| merged | RF_Importance | 0.9708 | 4,054 | 0.9542 | 20 | 7 / 8 | 0.0166 | 0.416 | 0.540 (ElasticNet) |

**How the registered predictions fell.**

- **P1, parsimony holds: HOLDS on both.** 19 features against 1,391 on COAD
  merged and 20 against 4,054 on BRCA merged, and 8 to 22 features on every
  single layer against the 90 to 4,054 used by whichever method led it.
- **P2, parsimony stays cheap, meaning within 0.01 AUC on the merged matrix:
  FAILS on both.** COAD concedes 0.0104 and BRCA 0.0166. Both are close to the
  threshold and both are over it. The registered prediction was wrong and it is
  recorded as wrong.
- **P3, the stability caveat replicates: HOLDS.** ElasticNet or LASSO carries the
  highest Kuncheva on 9 of the 10 cohort-layer combinations above, as on LGG.
- **P4, the advantage erodes with sample size: HOLDS.** BRCA, with 671 samples,
  concedes 0.0166 on the merged matrix against LGG's 0.0006 at 247 samples.
- **P5, the BRCA panel contains recognisable breast-cancer biology: HOLDS.** See
  5.6.

**What is new against LGG is the size of the AUC concession.** On LGG every gap
was 0.0006 to 0.032, and section 5.1's reading, that nobody separates, was fair.
On COAD and BRCA the single-layer gaps are 0.011 to 0.060, so on those cohorts
SelectOmics does pay measurable AUC for its parsimony. The merged matrix remains
its best layer on both, which is the layer the package is built for.

Two caveats on reading the table. The gaps are against the best of eight methods
per layer, not against a fixed comparator, so they are a worst case. And section
10 measures a seed-driven AUC range of 0.039 on BRCA miRNA, which is larger than
several of these gaps, so a ranking on a single seed is not a measurement of the
method.

**PermImportance is degenerate on BRCA** and the table hides it: it selects 1
feature in six folds and all 11,343 in the other four on mRNA, and 1 or all
34,021 on merged. Its summary row is an average of two unrelated behaviours.

### 5.6 Is the BRCA panel clinically meaningful?

A short panel is only useful if its contents are defensible, so the registered
test (P5) asks whether the panel contains any of eight canonical breast-cancer
markers: ESR1, PGR, ERBB2, FOXA1, GATA3, MKI67, MYBL2 and BIRC5. Counting over
the 10 folds, pooled across all features selected:

| Method | Panel size, min to max | Mean markers found | **Markers per 100 features selected** |
|---|---|---:|---:|
| **SelectOmics** | 15 to 27 | 2.1 of 8 | **10.345** |
| SHAP | 577 to 640 | 3.7 of 8 | 0.610 |
| RFECV | 340 to 1,702 | 4.2 of 8 | 0.325 |
| LASSO | 4,359 to 4,983 | 7.1 of 8 | 0.149 |
| RF_Importance | 3,999 to 4,103 | 5.4 of 8 | 0.133 |
| ElasticNet | 6,817 to 7,490 | 7.3 of 8 | 0.100 |
| VarCorr_Baseline | 11,223 to 12,619 | 4.0 of 8 | 0.034 |
| PermImportance | 1 to 34,021 | 5.8 of 8 | 0.024 |

BRCA merged. The mRNA layer gives the same ordering, SelectOmics at 10.417
markers per 100 against RFECV's 0.752.

**Both halves of this matter, and they point in opposite directions.**

- **Enrichment: SelectOmics leads by 17 times.** One feature in ten of its panel
  is a canonical marker, against one in 160 for the next-best method and one in
  1 000 for ElasticNet. For an assay where every additional target costs money,
  that is the number that decides whether a panel is worth building.
- **Coverage: SelectOmics finds 2 of the 8, ElasticNet finds 7.3.** Specifically
  **FOXA1 in 10 of 10 folds and ESR1 in 9 of 10**, with MKI67 in 2. It captures
  the oestrogen-receptor axis and misses ERBB2, GATA3, MYBL2 and BIRC5 almost
  entirely. For a study that wants the full biology of the subtypes, that is a
  real loss, and ElasticNet's 7,000 features recover it.

So the panel is enriched rather than complete. On a five-subtype problem defined
partly by HER2 status, a panel that reliably reports ER and not HER2 is useful
and not sufficient, and that should be said plainly rather than softened. One
partial consolation from a different layer: section 10.1's recurrent BRCA miRNA
set contains mir-4728, which is intronic to ERBB2 and co-amplified with it, so
the HER2 axis is reachable on miRNA even where the mRNA panel misses it.

---

## 6. Step decomposition and ablation

Cumulative prefixes, each starting from the raw feature matrix, plus isolated
single steps. **The two groups do not cover the same scenarios**, so they are
tabulated separately: the cumulative arms run everywhere, while ablating a
single step is only informative where that step has something to ablate, so the
isolated arms run on `adversarial_easy` and `omics_tiny_n` only. Those two are
among the hardest in the set, and a 2-scenario mean read against a 10-scenario
mean flatters the isolated arm by several tenths. Both are development split.

Cumulative arms, 10 scenarios:

| Arm | F1 | Precision | Recall | Kuncheva | n | s/trial |
|---|---:|---:|---:|---:|---:|---:|
| **SelectOmics** (1+2+3) | **0.804** | **0.970** | 0.730 | **0.690** | 8.2 | 96.9 |
| `SO_S1->2` | 0.793 | 0.953 | 0.735 | 0.673 | 9.4 | 94.5 |

Every arm on the 2 ablation scenarios, which is the only comparison between the
isolated steps and the pipeline that holds the problem fixed:

| Arm | F1 | Precision | Recall | Kuncheva | n | s/trial |
|---|---:|---:|---:|---:|---:|---:|
| **SelectOmics** (1+2+3) | 0.611 | **1.000** | 0.445 | 0.399 | **6.6** | 12.5 |
| `SO_S1->2` | 0.611 | **1.000** | 0.445 | 0.399 | **6.6** | 7.4 |
| `SO_S2_only` | **0.613** | **1.000** | 0.445 | **0.425** | **6.6** | **5.1** |
| `SO_S3_only` | 0.413 | 0.767 | 0.400 | 0.177 | 9.4 | 262.5 |
| `SO_S1_only` | 0.160 | 0.087 | **1.000** | 0.044 | 167.7 | 7.1 |

There is no `SO_S1->2->3` arm: with three selection steps the full pipeline
*is* the 1+2+3 prefix, and carrying both ran the identical configuration twice.

**Step 2 does the work, and on these two scenarios it is the whole of it.**
Held to the same problem, Step 2 alone and the full pipeline are the same
panel: F1 0.613 against 0.611, identical precision, recall and panel size, with
Step 2 alone marginally the more stable and 2.4x faster. Step 1 adds nothing to
the delivered panel here, and Step 3 is gated off. Read it against the
cumulative table instead and Step 2 alone appears to lose 0.19 to the pipeline,
which is an artefact of comparing it on the two hardest scenarios against a
mean over ten.

**Step 1 alone is close to useless but not pointless** (F1 0.160, precision
0.087): it cuts p by an order of magnitude so Step 2 runs on a tractable
matrix, and its recall of 1.000 means it discards essentially no true features.

**Step 3 fired in 1 of 55 runs**, those being the 11 development scenarios at
5 seeds, which is the 10 above plus `null_control`. It self-skips below
`MIN_FEATURES_FOR_RFECV = 30`, and Steps 1+2 deliver a mean of 8 features, so
the gate almost never opens. The +0.011 F1 that `SelectOmics` shows over
`SO_S1->2` comes essentially from that single firing, on `omics_multiclass`,
where Step 3 took 70 features to 9 and F1 from 0.293 to 0.857.

**So on this benchmark the shipped pipeline is effectively Step 1 to Step 2**,
with Step 3 as a standalone tool (`SO_S3_only` at F1 0.413 on the two ablation
scenarios, comfortably ahead of Step 1 alone but below Step 2 alone on the same
two) and as a rarely-triggered safety net for unusually wide Step 2 output.
Step 3 in isolation was later run on every scenario under logistic regression,
where it beats the composed pipeline where n/p is at least 0.1 and loses where
p greatly exceeds n; `ALGORITHM_VERIFICATION.md` section 8.4 is that record.

That is an honest description of what runs here, and section 7 records the
attempts to change it. It does not generalise: on the MLOmics miRNA cohorts
Step 2 leaves 93 to 116 features, the gate opens every time, and Step 3
determines the delivered panel in two runs of three. See section 10.

---

## 7. Architecture experiments, all negative

Three attempts to make Step 3 a routine part of the pipeline rather than a rare
event. All are implemented and available; none is the default, because all made
results worse. They are recorded so the next person does not repeat them.

**The constraint behind all three** is the consensus ceiling. Steps 2 and 3
intersect two stages at every rung of the relaxation ladder: even at one vote a
feature must have been kept by some replicate in **every** stage. The ceiling is
therefore the size of that one-vote intersection, and `min_features_floor` is
explicitly clamped to it. Asking a step for more features cannot exceed what the
votes support.

### 7.1 Lowering the Step 3 entry gate (tried, reverted)

Measured on panels that are half noise, the gate looks like it should sit near
10 rather than 30: Step 3 beats a pass-through from `p_in` 10 upward, at
precision 1.000 throughout.

But that is not the panel Step 2 delivers. Step 2 output is nearly pure signal
(precision 0.970), so elimination has no noise to remove and can only cut true
features. Measured end to end at a gate of 10:

| Scenario | Step 2 to Step 3 | F1 | time |
|---|---|---|---|
| `omics_standard` | 10 to 1 | 1.000 to 0.182 | 0.1 s to 57 s |
| `omics_genomics` | 10 to 1 | 1.000 to 0.182 | 0.1 s to 62 s |
| `omics_genomics` | 10 to 2 | 1.000 to 0.333 | 0.1 s to 61 s |

Step 2 delivered perfect panels and Step 3 destroyed them. The gate stays at 30:
it is a proxy for "has this panel already been filtered to purity?", which is
not otherwise observable at runtime.

**The discontinuity at the boundary is the intended consequence, and it is
rarely reached.** A threshold makes panel length non-monotone in Step 2's
strictness: a Step 2 output of 29 is passed through whole while 30 is narrowed,
so tightening Step 2 across that line LENGTHENS the delivered panel. That is
the gate working rather than failing, because the table above is what happens
when Step 3 is handed a panel below the line, and skipping is the better of the
two actions there.

How often the line is approached, counted over every Step 2 output recorded in
`results_seed_stability`, 75 observations across 125 runs and 25
configurations:

| Step 2 output | Observations |
|---|---|
| 22 to 25 | 5 |
| 29 | 1 |
| 30 or 31 | 0 |
| 36 to 59 | 5 |
| 69 to 192 | 64 |

Two of 75 fall in the 25 to 35 window and one sits exactly on the near side of
the line. The distribution is bimodal around the gate, clustering well below it
at 22 to 25 and well above it from 93 to 192, so the boundary sits in a sparsely
populated region. That is a reason not to redesign the gate, not a reason to
call it unreachable: the one observation at 29 is OV Methy, which the user guide
records as the near-miss case, skipping the most expensive step on a single
feature's margin.

### 7.2 `step2_role="prefilter"` (available, not default)

Declares Step 2 a candidate generator, targeting twice the Step 3 gate and
dropping the agreement brake so Step 3 engages. 11 scenarios x 5 seeds:

| Arm | F1 | Precision | Step 3 fired | s/trial |
|---|---:|---:|---:|---:|
| `terminal` (default) | **0.849** | **0.902** | 0/50 | **145** |
| `prefilter` | 0.785 | 0.760 | 11/50 | 1 255 |

**When Step 3 did fire it worked exactly as intended**: across those 11 runs it
took Step 2 candidate sets from F1 0.336 to **0.818 at precision 0.983**. The
cascade is real.

**It just rarely fires.** Prefilter asked for 60 features and reached them in
**5 of 50** runs, because the ceiling ignores the floor. In the other 39 it
degenerated into "Step 2 with the brake off", which was better on some scenarios
(`omics_tiny_n` +0.111, `adversarial_easy` +0.168) and much worse on others
(`omics_high_dim` -0.379).

### 7.3 `allow_union_rung=True` (available, not default)

Adds a union ladder below the intersection ladder, raising the ceiling from
"kept by someone in every stage" to "kept by someone in any stage". This is the
only lever that moves the ceiling, and it works:

| Arm | after Step 2 | Step 3 fired | F1 | Precision | Recall | null-control FPs |
|---|---:|---:|---:|---:|---:|---:|
| `terminal` | 10.8 | 0/50 | **0.849** | **0.902** | 0.844 | 9.4 |
| `prefilter` | 24.7 | 11/50 | 0.785 | 0.760 | **0.901** | **4.2** |
| `terminal +union` | 17.4 | 5/50 | 0.755 | 0.726 | 0.897 | 17.0 |
| `prefilter +union` | **98.3** | **45/50** | 0.411 | 0.318 | 0.860 | 24.4 |

`prefilter +union` finally delivers the cascade: about 98 candidates, with
Step 3 firing in 45 of 50 runs. **And it is the worst arm in the table.** Step 3
prunes 98 to 46 at precision 0.318, so roughly 31 of the 46 are noise. Recall
stays high at 0.860, meaning the true features are in there, buried.

**Under a linear model the union rung collapses entirely.** Every figure in the
table above is XGBoost, the default. Re-measured under logistic regression and
support vector machines, the union ladder is flat: the same 582 or 639 features
of 2000 at every rung from unanimity down to one vote. The union rung asks for
votes in at least one stage, and under both linear models the L1 stage selects
so broadly that it votes unanimously for everything it was given, satisfying
the union on its own at every level. Turning the flag on under logistic
regression took the delivered panel from 3 features to 582 of 2000. Random
forests behave like XGBoost. `ALGORITHM_VERIFICATION.md` section 4 has the
matrix and the agreement-label defect this exposed.

**Conclusion.** The intersection is not an implementation artefact to be
relaxed. It is what produces precision 0.970 under the default classifier, and
under that classifier precision is what the entire advantage rests on. The
second clause is narrower than it looks: on the same scenarios `"RF"` reaches
a higher F1 at precision 0.748, so the advantage does not rest on precision
everywhere. What does generalise is the first clause, because relaxing the
intersection costs more than it returns under every classifier measured. Every
route to a more permissive Step 2 costs more than it returns as a *default*,
because the candidate set a permissive Step 2 produces is too dilute for Step 3
to repair. The linear-model result above strengthens
this: the intersection requires both stages and is therefore immune to a stage
that has stopped discriminating, which the union rung is not.

#### As a deliberate sensitivity setting

`terminal +union` is the one arm worth offering to a user who would rather
carry a false feature than miss a true one. It buys 5 recall points for 18
precision points, four extra features and 1.8x the runtime. `prefilter` reaches
the same recall at nine times the runtime, and the two together are the worst
arm in the table, so the sensitivity setting is the union rung alone.

Where the trade lands is not uniform, and it runs against this package's own
target regime:

| Scenario | n / p | Precision | Recall |
|---|---|---|---|
| `adversarial_easy` | 500 / 200 | 1.000 -> 1.000 | 0.62 -> **0.80** |
| `omics_imbalanced` | 200 / 1 000 | 1.000 -> 0.912 | 0.80 -> **0.947** |
| `omics_lowcorr` | 100 / 2 000 | 0.980 -> 0.900 | 0.84 -> 0.90 |
| `omics_imbalanced_std` | 100 / 2 000 | 0.938 -> 0.878 | 0.72 -> 0.74 |
| `omics_standard` | 100 / 2 000 | 0.980 -> **0.652** | 0.92 -> 0.98 |
| `omics_interaction` | 200 / 2 000 | 0.870 -> **0.517** | 0.90 -> 0.92 |
| `omics_high_dim` | 100 / 5 000 | 0.752 -> **0.247** | 0.96 -> 1.00 |
| `omics_genomics` | 200 / 10 000 | 1.000 -> **0.655** | 1.00 -> 1.00 |

`omics_multiclass` and `omics_tiny_n` are unchanged by it.

It is a clear win at p in the hundreds and a clear loss at p in the thousands.
On `omics_genomics` it costs a third of the precision and buys nothing at all,
because recall was already 1.000. The pattern is that the union rung pays only
where recall is genuinely short, and recall is rarely short in the sparse
high-p regime: what is scarce there is precision.

For comparison, the sensitivity-first baselines in §2.1 reach recall 0.893
(LASSO) at precision 0.501 and recall 1.000 (ElasticNet) at precision 0.232, so
even in this mode the panel is markedly cleaner than theirs. Read that across
tables rather than as a paired result: the arms here run a plain
`SelectOmicsConfig` and score the default at recall 0.844, where §2.1's
SelectOmics arm scores 0.730.

**No preset ships for this.** A preset is regime advice, and the regime where
this setting wins is not the one the package targets; naming it would invite
its use exactly where it does the most damage. It is one documented flag.

---

## 8. Does the recommendation generalise?

The recommendation picks one step's panel from validation on the training
split, which is also where every panel's features were selected. So the choice
is scored on the data it was made from. `nested_recommendation.py` tests it
with 5-fold nested CV: each outer fold reruns selection, validation and the
recommendation on its training portion only, then scores every step's panel on
the held-out fold. 7 datasets, 35 outer folds.

| Dataset | Recommended | Panel | Held-out AUC | All features | Best step, hindsight | Selection optimism | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| GBM miRNA (325 f, 5 classes) | Step 3 x5 | 18.6 | 0.837 | 0.848 | 0.858 | +0.016 | |
| OV miRNA (321 f, 4 classes) | Step 3 x5 | 22.2 | 0.877 | 0.888 | 0.898 | +0.020 | |
| LGG miRNA (328 f, 3 classes) | Step 3 x5 | 22.6 | 0.979 | 0.976 | 0.982 | -0.002 | |
| `omics_multiclass`, prefilter | Step 3 x5 | 11.8 | 0.985 | 0.985 | 0.990 | +0.003 | 0.991 |
| `omics_standard`, prefilter, 15 models | Step 3 x5 | 5.8 | 0.996 | 0.996 | 1.000 | +0.003 | 0.731 |
| `omics_high_dim`, terminal | Step 2 x5 | 9.2 | 0.996 | 0.996 | 0.998 | +0.006 | 0.720 |
| `null_control`, terminal | Step 2 x5 | 20.8 | **0.460** | 0.568 | 0.612 | **+0.402** | |

*Selection optimism* is the recommended panel's validation score minus its
held-out AUC, less the same gap for Step 0, which involves no selection. *Best
step, hindsight* takes whichever step scored highest on each held-out fold, so
it is an upper bound rather than an achievable result. F1 is ground truth for
the recommended panel; every panel with all features scores 0.002 to 0.012.

**On every dataset with signal the recommendation holds up.** Its panel is 14x
to 540x smaller than the full feature set, and its held-out AUC is within
0.011 of using every feature on all six (-0.011, -0.011, +0.003, 0.000, 0.000,
0.000). Where ground truth is known, the recommended panel had the best F1 of
any step on every fold. Optimism is at most 0.02.

**Validation cannot rank the panels; parsimony decides.** Within a fold, the
validation scores of the four panels do not track their held-out AUCs: the mean
Spearman correlation per dataset runs from -0.86 to +0.16 and is never
meaningfully positive. The panels validate within about
0.01 of each other, and the one-standard-error rule takes the smallest. It took
the last step on all 35 folds, and on this evidence that was right. Choosing
instead from held-out scores with the same rule would have picked the same step
on every dataset with signal, so that was not built.

**The rescue case costs nothing measurable.** On `omics_standard` under
prefilter, Step 3 cut 61 to 94 candidates to 5 to 7 features at precision 1.000
on every fold, keeping only 58% of the true features. Held-out AUC did not move
(0.996), because the signal is redundant: any half of the true set predicts as
well as all of it. The panel is incomplete, not wrong.

**The null control is the failure, and it is now guarded.** With no signal to
find, Step 2 fitted noise, validated at 0.84, and scored 0.46 held out, an
optimism of 0.40 against 0.02 at most with real signal. The quality label had
passed such a panel as CAUTION. `build_recommendation` now compares the
recommended panel with the least-selected one, which carries no selection, and
lowers the label when the gain exceeds `MAX_PLAUSIBLE_SELECTION_GAIN = 0.05`
(largest gain with real signal: 0.021; smallest on the null: 0.229). It changes
the label and never the choice.

---

### Ranking the steps on held-out folds

`enable_holdout_ranking` replaces the ranking above with one computed on folds
carved from the training split: each fold reruns the selection steps on its own
training portion and scores every step's panel on the rows held out from it, so
no panel is scored on the samples that selected it. The test split is untouched
either way. Run on the same seven datasets, at the default five folds:

| Dataset | Held-out ranking | Training-split ranking | Nested-CV reference | Ground truth |
|---|---|---|---|---|
| GBM miRNA | Step 3, 29 f | Step 3, 29 f | Step 3 | |
| LGG miRNA | Step 3, 24 f | Step 3, 24 f | Step 3 | |
| OV miRNA | Step 3, 20 f | Step 3, 20 f | Step 3 | |
| `omics_high_dim` | Step 2, 9 f | Step 2, 9 f | Step 2 | Step 2, F1 0.72 |
| `omics_multiclass` | **Step 2, 122 f** | Step 3, 11 f | Step 3 | Step 3 F1 **0.99** vs Step 2 0.18 |
| `omics_standard` rescue | **Step 2, 77 f** | Step 3, 3 f | Step 3 | Step 3 F1 **0.73** vs Step 2 0.24 |
| `null_control` | **Step 1, 592 f** | Step 2, 17 f | Step 1 | no signal to find |

Panel sizes are what each run delivered. The ground-truth column is the F1 of
those steps' panels as measured in the nested-CV runs above, on the same
datasets at the same settings, since these runs do not recompute it.

**It never improved a choice on these seven.** The two rankings agree on four datasets. On the
three where they differ, the held-out choice is worse or pointless: two panels
an order of magnitude larger whose ground-truth F1 is a fifth to a third of the
panel it replaced, and 592 noise features on the null control. The AUC
differences driving those switches were 0.002 to 0.025, against fold-to-fold
standard deviations of 0.008 to 0.22. On `omics_multiclass` Step 3 missed the
tolerance band by 0.002.

**The cause is structural.** At n << p, AUC barely separates panel sizes: a
panel carrying the true features plus a hundred noise ones predicts about as
well as the true ones alone, so the ranking turns on noise, and noise favours
the larger panel because it is closer to the full reference model. Three folds
instead of five moved which dataset it got wrong (OV instead of
`omics_multiclass`) without changing the pattern.

**What it does fix is the label, and the guard fixes that more cheaply.** On the
null control the held-out ranking reports 0.64 and labels the panel NOT
RECOMMENDED, where validation reports 0.81. The selection-optimism guard reaches
a warning from the training split alone, at no extra runtime, which is why it is
the default protection and this flag is off.

**This evidence is narrower than it looks, and section 10.7 is the other half of
it.** Five of these seven datasets are synthetic, and on them Steps 1 and 2
leave a mean of 8 features, so Step 3 self-skips below `MIN_FEATURES_FOR_RFECV =
30` and fires once in 55 runs. The three real cohorts here each ran at a single
seed. So the decision the flag was rejected on is a Step 1 against Step 2
decision on panels of 3 to 592 features, and that is not the decision it was
later found to fix. On GBM and OV miRNA across five seeds, where Step 2 leaves
93 to 116 features and Step 3 therefore runs on every one, holdout ranking
delivered one step on all five seeds against two or three under the default, and
*gained* 0.0078 and 0.0241 mean held-out AUC. Section 10.7 has the measurement
and the pre-registration that was wrong about it.

Both results stand. On synthetic data at n << p with a handful of true features,
holdout ranking picks the larger panel for noise reasons and loses ground truth.
On a real layer wide enough for Step 3 to run, it corrects a bias that was
costing both accuracy and reproducibility. The error in the earlier version of
this section was not the measurement; it was stating a conclusion drawn on
synthetic data as though it held everywhere.

**When to switch it on.** When Step 3 runs and the step choice moves between
seeds, which on these cohorts means a Step 2 panel of 90 or more (section 10.7).
When predictive AUC on new samples is the deliverable rather than a short panel.
Or when you want an honest step comparison for its own sake. It costs one extra
run of the selection steps per fold, about six times a normal run at the default
five folds.

**When to leave it off.** When Steps 1 and 2 already leave a short panel, so
Step 3 self-skips and the choice is between panels an order of magnitude apart
in length but not in kind. That is the synthetic regime above, and it is where
the flag does harm. It stays off by default because every published number in
this document was measured with it off, and because the regime it helps is
identifiable from a single run's step sizes.

---

## 9. Computational cost

Mean seconds per synthetic trial:

| Method | s/trial | vs SHAP | F1 | F1 per second |
|---|---:|---:|---:|---:|
| RF_Importance | 0.4 | 0.5x | 0.152 | 0.401 |
| SHAP | 0.8 | 1x | 0.577 | 0.737 |
| ElasticNet | 3.1 | 4x | 0.302 | 0.098 |
| LASSO | 3.5 | 5x | 0.548 | 0.155 |
| RFECV | 11.1 | 14x | 0.423 | 0.038 |
| PermImportance | 16.3 | 21x | 0.190 | 0.012 |
| **SelectOmics** | **96.9** | **124x** | **0.804** | **0.008** |

**On F1 per second SelectOmics is last by two orders of magnitude.** 124 times
the runtime of SHAP for +0.227 F1. That is a bad trade if F1 is the only
objective. It is a reasonable one if the deliverable is a panel of 8 features at
precision 0.970 that will reproduce, which nothing else here provides at any
price. On a single dataset the absolute cost is minutes.

On real data the cost is worse: **6 828 s per fold** on the 34k integrated LGG
matrix, 29 times LASSO.

---

## 10. Seed stability: the same data, a different seed

Every stability figure above varies the **data**. The synthetic Kuncheva index
of 0.690 regenerates the matrix for each seed, and the real-data figures in
section 5.3 vary the cross-validation fold. Neither answers the question a user
asks when the cohort is fixed and the panel is the product: **run it again with
a different seed, and do the same features come back?**

Protocol, predictions and deviations were registered before the first run in
`PREREGISTRATION_SEED_STABILITY.md`. Five seeds, 1 to 5, XGBoost,
`n_consensus_models=5`, `quick_tune_iterations=10`, `n_bootstrap=30`, nothing
tuned per tier. `random_seed` seeds both the train/test split and the consensus
replicates, so Arm A varies both, as a user does, and Arm B holds one split
fixed and varies only the models.

### 10.1 Do the same features come back?

This is the question that matters, and it has to be asked of panels of
comparable size. The seed can change which step ends the pipeline (section
10.4), and comparing a 9-feature panel against a 116-feature one measures the
size difference rather than the agreement. So the table below takes the **last
completed step** from every seed, which is the same stage of the same pipeline
each time, and counts how many seeds each feature appears in.

| Cohort | Panels | Distinct features | In 5/5 | 4/5 | 3/5 | 2/5 | **1/5 only** |
|---|---|---:|---:|---:|---:|---:|---:|
| Synthetic, Arm A | 9 to 10 | 10 | 8 | 2 | 0 | 0 | **0** |
| Synthetic, Arm B (split fixed) | 10 to 11 | 13 | 10 | 0 | 0 | 0 | **3** |
| BRCA miRNA | 16 to 19 | 29 | 7 | 5 | 4 | 4 | **9** |
| GBM miRNA | 5 to 11 | 14 | 4 | 1 | 3 | 2 | **4** |
| OV miRNA | 6 to 14 | 24 | 2 | 1 | 4 | 1 | **16** |
| BRCA mRNA | 22 to 25 | 70 | 4 | 4 | 4 | 9 | **49** |

**On synthetic data the answer is yes, and on real cohorts it is partly.** The
recurrent set, features appearing in at least four of five seeds, is 10 of 10 on
synthetic, **12 of 29 on BRCA miRNA, 5 of 14 on GBM, 3 of 24 on OV and 8 of 70
on BRCA mRNA**. The worst case is BRCA mRNA, where **49 of the 70 distinct
features were selected by exactly one seed**, with OV next at 16 of 24.

A single run therefore reports a panel of which roughly a third to a half is
reproducible on the best cohort and about a tenth on the worst. That is the
headline of this section, and it is not an artefact of which step won: on BRCA
mRNA the recommendation chose the same step on all five seeds.

**It is also not particular to this method.** Measured identically, LASSO recurs
at 23% to 45% on the same cohort layers and elastic net at 28% to 58%, against
SelectOmics's 11% to 41%, and no method reaches 58% anywhere. What this section
bounds is single-seed feature selection at n << p, not SelectOmics against the
alternatives. Section 10.2 is the comparison, and it is needed to read this one.

**But the recurrent features are the biologically meaningful ones**, which is
what makes the recurrent set worth using rather than merely smaller. On BRCA
mRNA, 5 of the 8 recurrent features are PAM50 genes (ESR1, FOXA1, KRT17, MLPH
and SFRP1, with MPHOSPH6, CENPA and KRT16 making up the rest), against 6 of the
other 62 features. That is 62% against 10%, so recurrence across seeds enriches
for the established subtype genes about six-fold. The PAM50 membership of those
five was checked against the published signature; the 6-of-62 figure uses a
49-name list transcribed from a secondary source and should be confirmed against
Parker et al. before it is relied on.

### 10.2 Is this specific to SelectOmics?

Section 10.1 reads as a fault of this pipeline, and that reading is only earned
if the comparators hold still. They were never measured, so they have been, under
the same protocol and with predictions declared first in
`PREREGISTRATION_SEED_STABILITY_COMPARATORS.md`: LASSO and elastic net as the
published benchmark implements them, each seed building its own train/test split
with the same function the pipeline uses, so for a given seed both arms see the
identical split.

The comparison is the **recurrent fraction**, the share of the distinct features
a method produces over five seeds that appear in at least four of them. It is
used because these methods return panels one to three orders of magnitude longer
than SelectOmics, which makes a raw count meaningless.

| Cohort | Method | Panels | Distinct | Recurrent | **Recurrent %** | Overlap | Kuncheva |
|---|---|---|---:|---:|---:|---:|---:|
| Synthetic | **SelectOmics** | 9 to 10 | 10 | 10 | **100%** | 0.989 | 0.957 |
| | LASSO | 10 to 12 | 14 | 10 | 71% | 0.964 | 0.920 |
| | ElasticNet | 20 to 29 | 52 | 13 | 25% | 0.668 | 0.602 |
| BRCA miRNA | **SelectOmics** | 16 to 19 | 29 | 12 | **41%** | 0.721 | 0.673 |
| | LASSO | 102 to 113 | 191 | 59 | 31% | 0.621 | 0.379 |
| | ElasticNet | 106 to 125 | 203 | 71 | 35% | 0.671 | 0.397 |
| GBM miRNA | **SelectOmics** | 5 to 11 | 14 | 5 | 36% | 0.864 | 0.688 |
| | LASSO | 85 to 90 | 156 | 61 | 39% | 0.678 | 0.522 |
| | ElasticNet | 98 to 103 | 157 | 73 | **46%** | 0.742 | 0.588 |
| OV miRNA | **SelectOmics** | 6 to 14 | 24 | 3 | 12% | 0.557 | 0.430 |
| | LASSO | 74 to 82 | 122 | 55 | 45% | 0.720 | 0.589 |
| | ElasticNet | 90 to 99 | 135 | 78 | **58%** | 0.787 | 0.654 |
| BRCA mRNA | **SelectOmics** | 22 to 25 | 70 | 8 | 11% | 0.381 | 0.369 |
| | LASSO | 1 545 to 1 818 | 3 754 | 861 | 23% | 0.564 | 0.461 |
| | ElasticNet | 2 376 to 2 733 | 5 242 | 1 450 | **28%** | 0.611 | 0.470 |

**Seed sensitivity is a property of the regime, not of this pipeline.** No method
on any cohort layer exceeds 58% recurrence. Elastic net on OV miRNA, the most
seed-stable cohort result in the table, still leaves 57 of its 135 features
appearing in fewer than four of five seeds.

**SelectOmics is not uniformly worse, and on one layer it is best.** It leads both
comparators on BRCA miRNA, 41% against 31% and 35%, and holds the highest
Kuncheva index on two of the four cohort layers, and on synthetic data. It is
within 10 points on GBM
and clearly behind on OV, 12% against 45% and 58%, and on BRCA mRNA, 11% against
23% and 28%.

**The fraction and the count tell different stories, and both are needed.** The
comparators reach their higher fractions on lists of 122 to 5 242 distinct
features. On BRCA mRNA elastic net's 28% is 1 450 recurrent features and
SelectOmics's 11% is 8. A high recurrent share of a list nobody can assay is not
the same product as a short panel, so this table does not overturn section 5.2 or
10.1; it bounds how they should be read.

**None of this was measured when section 10.1 was first written**, and that
version of it read as a fault of SelectOmics. It is a real limitation that a
single seed does not determine the panel. It is not a limitation that
distinguishes SelectOmics from the standard alternatives, and the earlier
wording is corrected rather than quietly replaced: the record is in
`PREREGISTRATION_SEED_STABILITY_COMPARATORS.md` section 6.

**Is the comparison fair? The panels differ in length by up to 70-fold.** The
table above puts SelectOmics panels of 5 to 25 features beside comparator
panels of 74 to 2 733. Recurrent fraction, Jaccard and the overlap coefficient
all rise with panel length, because a method that selects most of a layer
cannot help repeating itself. So the comparison needs a width control before it
can support any claim about the methods. Two were applied, post hoc, to the
runs already recorded.

The first is a **width-matched null**: if a method drew panels of its own
observed sizes at random from the same layer, what recurrent fraction would it
reach by chance? Treating each feature's appearance as independent with
probability q = k/p, the expected recurrent fraction is
`(5q^4(1-q) + q^5) / (1 - (1-q)^5)`, and this was confirmed by drawing 6 000
sets of fixed-size random panels. The second is the **Kuncheva index**, already
in section 10.3, which corrects for chance agreement analytically.

| Layer | Method | Sizes | Panel as % of layer | Recurrent | Null | Excess | Kuncheva |
|---|---|---|---:|---:|---:|---:|---:|
| BRCA miRNA | SelectOmics, default | 16 to 19 | 6% | 41% | 0.0% | **+41.4** | **0.673** |
| | SelectOmics, held-out rank | 179 to 192 | 65% | 67% | 43.8% | +22.9 | 0.447 |
| | LASSO | 102 to 113 | 37% | 31% | 7.2% | +23.7 | 0.379 |
| | ElasticNet | 106 to 125 | 41% | 35% | 10.1% | +24.9 | 0.397 |
| GBM miRNA | SelectOmics, default | 5 to 11 | 3% | 36% | 0.0% | +35.7 | **0.688** |
| | SelectOmics, held-out rank | 93 to 113 | 36% | 34% | 6.7% | +27.2 | 0.422 |
| | LASSO | 85 to 90 | 31% | 39% | 3.9% | +35.2 | 0.522 |
| | ElasticNet | 98 to 103 | 35% | 46% | 6.1% | **+40.4** | 0.588 |
| OV miRNA | SelectOmics, default | 6 to 14 | 3% | 12% | 0.0% | +12.5 | 0.430 |
| | SelectOmics, held-out rank | 110 to 116 | 40% | 78% | 9.1% | **+69.0** | **0.794** |
| | LASSO | 74 to 82 | 28% | 45% | 2.8% | +42.3 | 0.589 |
| | ElasticNet | 90 to 99 | 34% | 58% | 5.3% | +52.4 | 0.654 |
| BRCA mRNA | SelectOmics, default | 22 to 25 | 0.2% | 11% | 0.0% | +11.4 | 0.369 |
| | LASSO | 1 545 to 1 818 | 15% | 23% | 0.4% | +22.5 | 0.461 |
| | ElasticNet | 2 376 to 2 733 | 23% | 28% | 1.6% | **+26.1** | **0.470** |

**The width control does not rescue the default configuration, and an earlier
reading of this section said it would.** The comparators' nulls are 0.4% to
10.1%, so subtracting chance moves their figures by a few points and leaves the
ordering intact. Elastic net's 58% on OV against SelectOmics's 12% becomes
+52.4 against +12.5. The deficit on OV and BRCA mRNA is real, it is about which
features the short panels pick, and it is not an artefact of measuring long
panels against short ones. Normalising by the headroom above the null,
`(observed - null) / (100 - null)`, gives the same verdicts on all four layers.

**What the control does change is the size of the confound in one direction.**
The one place the null is large is SelectOmics's own held-out-ranking panels on
BRCA miRNA, where 179 to 192 features is 65% of the layer and 43.8% recurrence
is available for nothing. Its 67% is therefore worth less than it looks, +22.9
against elastic net's +24.9, and the apparent win on that row disappears. Any
future comparison involving panels that wide needs this correction, which is
the reason it is recorded here rather than left as an aside.

**On Kuncheva, which is the chance-corrected index this document already
reports, SelectOmics leads on 2 of the 4 layers with no configuration change**,
BRCA miRNA at 0.673 against 0.379 and 0.397, and GBM at 0.688 against 0.522 and
0.588. So "less reproducible than LASSO and elastic net" was never a clean
result for the comparators: it holds on the recurrent fraction and it does not
hold on the index.

**What does close the gap is a different configuration, not a fairer metric.**
Held-out ranking (section 10.7) takes OV from 12% recurrent to 78%, and that
survives every correction: +69.0 against elastic net's +52.4, Kuncheva 0.794
against 0.654. It is the highest reproducibility measured anywhere in this
document on real data, by any method. The price is the panel, 110 to 116
features instead of 6 to 14.

**Where that leaves the claim.** Taking the best SelectOmics configuration per
layer, it leads on 2 of 4 layers by recurrent fraction, excess over null and
headroom alike, and on 3 of 4 by Kuncheva. Taking the default alone, it leads on
1 of 4 and on 2 of 4 by Kuncheva. Neither tally makes SelectOmics the more
reproducible method, and neither supports the flat statement that it is the less
reproducible one. The defensible summary is that on the recurrent fraction the
comparators lead on most layers, on the chance-corrected index SelectOmics
leads on most, and no method anywhere produces a panel a user could call
reproducible.

**This analysis is post hoc.** It was prompted by the question of whether the
comparison was fair, after the runs were complete, and it re-analyses recorded
panels rather than adding data. The nulls and indices are computed by the
harness's own `_agreement`, so the definitions match every other number here,
and `width_null.py` reproduces the table.

**Does any of it survive an interval? Five seeds is not many.** Everything above
is a point estimate from five panels, and the rest of this document now reports
a 95% interval beside every held-out score, so the stability indices should not
be exempt. Two tools suit n = 5. A **delete-one jackknife over seeds** recomputes
each index on the five leave-one-seed-out subsets and takes
`estimate +/- 1.96 * SE_jack`. And because the comparator runs used the same
split as SelectOmics at a given seed, the ten **seed-pairs are matched**, so the
per-pair Jaccard difference can be read directly and tested with an exact sign
test. Seeds are not resampled with replacement: a duplicated seed scores
agreement 1.000 against itself and would inflate every index.

| Layer | Metric | SelectOmics, default | LASSO | ElasticNet | Resolved? |
|---|---|---|---|---|---|
| BRCA miRNA | Kuncheva | **0.673 [0.521, 0.825]** | 0.379 [0.309, 0.449] | 0.397 [0.345, 0.449] | yes, SO ahead |
| | recurrent % | 41.4 [15.6, 67.1] | 30.9 [26.5, 35.3] | 35.0 [30.1, 39.9] | no |
| | trustworthy % of panel | 71.4 [44.8, 98.0] | 56.0 [46.9, 65.1] | 60.7 [52.7, 68.7] | no |
| GBM miRNA | Kuncheva | 0.688 [0.595, 0.781] | 0.522 [0.445, 0.599] | 0.588 [0.523, 0.653] | no |
| | recurrent % | 35.7 [7.0, 64.4] | 39.1 [31.0, 47.2] | 46.5 [35.9, 57.1] | no |
| | trustworthy % of panel | 61.0 [24.6, 97.4] | 69.8 [61.3, 78.3] | 73.0 [62.9, 83.1] | no |
| OV miRNA | Kuncheva | 0.430 [0.294, 0.566] | 0.589 [0.526, 0.652] | **0.654 [0.615, 0.693]** | yes, EN ahead |
| | recurrent % | 12.5 [-6.9, 31.9] | 45.1 [37.2, 52.9] | **57.8 [52.6, 63.0]** | yes, EN ahead |
| | trustworthy % of panel | 34.1 [-6.5, 74.6] | 69.8 [59.3, 80.3] | 81.1 [73.3, 88.8] | no |
| BRCA mRNA | Kuncheva | 0.369 [0.304, 0.434] | 0.461 [0.435, 0.487] | **0.470 [0.447, 0.493]** | yes, EN ahead |
| | recurrent % | 11.4 [6.7, 16.2] | 22.9 [20.9, 24.9] | **27.7 [25.3, 30.0]** | yes, EN ahead |
| | trustworthy % of panel | 34.8 [22.0, 47.6] | 49.6 [46.7, 52.5] | **55.2 [52.3, 58.2]** | yes, EN ahead |

*Trustworthy % of panel* is the recurrent set over the mean delivered panel
size, which is the form a user needs: of the features I was handed, how many
would come back. Counting all five metrics measured (the two above plus mean
Jaccard and mean overlap coefficient), the default is separated from the better
comparator on **1 of 5 metrics on BRCA miRNA, 0 of 5 on GBM miRNA, 4 of 5 on OV
miRNA and 5 of 5 on BRCA mRNA**.

**The paired test agrees, which matters because the two methods lean on
different assumptions.** Per-pair Jaccard over the ten matched seed-pairs:

| Layer | vs LASSO | vs ElasticNet |
|---|---|---|
| BRCA miRNA | +0.099, SO higher on 8/10, p = 0.109 | +0.062, 7/10, p = 0.344 |
| GBM miRNA | +0.041, 7/10, p = 0.344 | -0.034, 5/10, p = 1.000 |
| OV miRNA | -0.248, **0/10**, p = 0.002 | -0.333, **0/10**, p = 0.002 |
| BRCA mRNA | -0.142, 1/10, p = 0.021 | -0.191, **0/10**, p = 0.002 |

**So the claim splits cleanly in half, and this is the answer to it.** On BRCA
miRNA and GBM miRNA the methods are **not distinguishable**: intervals overlap on
nine of the ten metric-layer cells, and no sign test reaches significance. On OV
miRNA and BRCA mRNA the comparators are **genuinely and clearly more stable**:
zero or one of ten matched pairs favours SelectOmics, at p = 0.002 to 0.021, and
that is not a measurement artefact or a width effect. "SelectOmics is less
reproducible than LASSO and elastic net" is therefore unsupported on half the
layers tested and well supported on the other half, and the flat version of it
should not be stated either way.

**Why SelectOmics's intervals are three to ten times wider, which is a finding
rather than a nuisance.** Its panels are 10 to 100 times shorter, so dropping one
seed from a set of 16-feature panels moves an index far more than dropping one
from a set of 2 500-feature panels. On GBM its recurrent fraction is 35.7% with
an interval spanning 7.0 to 64.4, which is almost the whole available range.
**A short panel is intrinsically harder to measure stability on**, so a
point-estimate league table over-reads differences involving short panels in
whichever direction the noise fell. That is the sense in which the comparison
in the table above was unfair, and it is a different and more defensible claim
than the width artefact considered earlier, which the null showed was small for
the comparators.

Two honest caveats. The jackknife uses a normal approximation on a bounded
quantity, so it can place an endpoint outside the feasible range, and three in
the table do: OV's recurrent fraction at -6.9%, its trustworthy share at -6.5%,
and GBM's mean overlap coefficient at 0.864 [0.725, 1.003] where the
coefficient cannot exceed 1. They are reported unclipped because clipping them
would hide how hard the approximation is working at n = 5, and an interval that
runs off the end of its own scale is itself the signal that the estimate is
barely identified. And five seeds cannot be stretched further by any choice of
statistic: resolving the two undecided layers takes more seeds, not more
method. `stability_cis.py` reproduces every figure here.

### 10.3 The same thing measured as Kuncheva, for comparability

The figures above are not comparable with the published Kuncheva
indices, so here is the same data in those terms, plus the overlap coefficient,
which divides the intersection by the smaller panel instead of the union and so
ignores a size difference:

| Tier | n x p | Delivered sizes | Core | Union | Jaccard | Overlap | Kuncheva |
|---|---|---|---:|---:|---:|---:|---:|
| Synthetic, Arm A | 100 x 2 000 | 9 to 10 | 8 | 10 | 0.920 | 0.989 | **0.957** |
| Synthetic, Arm B | 100 x 2 000 | 10 to 11 | 10 | 13 | 0.895 | 0.973 | 0.944 |
| BRCA miRNA | 671 x 286 | 16 to 19 | 7 | 29 | 0.537 | 0.721 | **0.673** |
| GBM miRNA | 244 x 286 | 8 to 99 | 6 | 134 | 0.287 | 0.917 | **0.264** |
| OV miRNA | 284 x 286 | 9 to 116 | 6 | 134 | 0.323 | 0.869 | **0.244** |
| BRCA mRNA | 671 x 11 343 | 22 to 25 | 4 | 70 | 0.231 | 0.381 | **0.369** |

**Read the GBM and OV rows carefully.** Jaccard and Kuncheva both fall to about
a quarter, but the overlap coefficient is 0.917 and 0.869, which says the small
panel is largely contained in the large one. The collapse in those two indices
is mostly the seed changing the panel **size**, not the features disagreeing.
Quoting 0.264 against the published 0.690 without that qualification would
overstate the problem; quoting 0.917 without section 10.1 would understate it.
These two rows are also the two whose size instability section 10.7 repairs:
ranking the steps on held-out folds fixes the size and takes these indices to
0.422 and 0.794. It does not flatter the BRCA miRNA row, where Kuncheva falls
from 0.673 to 0.447 because the delivered panel grows to two thirds of the
layer and the index corrects for that.

**The BRCA mRNA row is the one with no such excuse.** Its panels are all 22 to
25 features, so there is no size mismatch to blame, and its overlap coefficient
is 0.381, the lowest measured here. Where the panel size is stable and the
overlap is still low, the features genuinely disagree between seeds.

### 10.4 Why the panel size moves

Scoring the last completed step rather than the recommended panel, over the same
five runs, separates the two effects:

| Tier | Last-step sizes | Core | Kuncheva, delivered | Kuncheva, last step |
|---|---|---:|---:|---:|
| BRCA miRNA | 16, 16, 17, 19, 16 | 7 | 0.673 | 0.673 |
| GBM miRNA | 10, 8, 5, 11, 7 | 4 | 0.264 | **0.688** |
| OV miRNA | 8, 7, 14, 9, 6 | 2 | 0.244 | **0.430** |
| BRCA mRNA | 23, 22, 23, 25, 22 | 4 | 0.369 | 0.369 |

On GBM the same runs give 0.264 for what the user receives and 0.688 for Step
3's own panel. On BRCA, where the choice never moved, the two are identical. So
the index collapses when and only when the step moves, which is the measurement
point of 10.3 rather than a second finding about the features. What the step
choice does cost is predictability of **size**: the same cohort and the same
data return 8 features or 99 depending on an integer.

One warning about reading the last column as a recommendation. Step 3's panel
being the more reproducible one does not make it the better one, and on these
two cohorts it is not, and nor is it on the third: scored on samples that did
not select it, Step 3's panel loses to Step 2's on 14 of 15 runs across GBM, OV
and BRCA miRNA (section 10.7). The columns measure reproducibility and nothing
else.

### 10.5 What decides the step

The recommendation keeps every panel whose composite score is within one
standard error of the best, then takes the smallest of them. The band is the
widest of the CV standard error, the bootstrap spread and the CI half-width,
floored at `MIN_SCORE_TOLERANCE = 0.005`. So Step 3's short panel is delivered
when its score lands inside that band, and Step 2's hundred-feature panel is
delivered when it does not. Every cohort run, with the band recomputed from the
table the choice was made on:

| Cohort | Seed | Band | Step 3's gap | Inside the band | Delivered | From |
|---|---:|---:|---:|---|---:|---|
| BRCA miRNA | 1 | 0.0117 | 0.0093 | yes, by 0.0024 | 16 | Step 3 |
| BRCA miRNA | 2 | 0.0110 | 0.0025 | yes | 16 | Step 3 |
| BRCA miRNA | 3 | 0.0131 | 0.0029 | yes | 17 | Step 3 |
| BRCA miRNA | 4 | 0.0126 | 0.0000 | yes, it topped | 19 | Step 3 |
| BRCA miRNA | 5 | 0.0162 | 0.0015 | yes | 16 | Step 3 |
| GBM miRNA | 1 | 0.0252 | 0.0156 | yes | 10 | Step 3 |
| GBM miRNA | 2 | 0.0302 | 0.0239 | yes | 8 | Step 3 |
| GBM miRNA | 3 | 0.0206 | 0.0457 | no, by 0.0251 | 93 | Step 2 |
| GBM miRNA | 4 | 0.0305 | 0.0059 | yes | 11 | Step 3 |
| GBM miRNA | 5 | 0.0337 | 0.0374 | **no, by 0.0037** | 99 | Step 2 |
| OV miRNA | 1 | 0.0267 | 0.0374 | no, by 0.0107 | 110 | Step 2 |
| OV miRNA | 2 | 0.0287 | 0.0609 | no, by 0.0322 | 116 | Step 2 |
| OV miRNA | 3 | 0.0231 | **0.0034** | yes | 14 | Step 3 |
| OV miRNA | 4 | 0.0303 | 0.0128 | yes | 9 | Step 3 |
| OV miRNA | 5 | 0.0243 | 0.0325 | no, by 0.0082 | 116 | Step 2 |

Four things follow, all measured rather than argued.

**The gate is set by the bootstrap spread** in all 15 runs, never by the CV
standard error and never by the floor. `n_bootstrap` is therefore what governs
how often a short panel is delivered.

**The gate narrows as n grows**, because the bootstrap spread does: 0.011 to
0.016 on BRCA at n=671, 0.023 to 0.030 on OV at n=284, 0.021 to 0.034 on GBM at
n=244. It also moves with the seed within a cohort, by up to 60% on GBM, so
both the score being tested and the window it must hit are in motion.

**Half the runs are near the boundary.** Measuring each run by how much the
decision had to spare, either the margin by which the chosen short panel cleared
the band or the margin by which a smaller panel missed it, **8 of the 15 miRNA
runs sit within 0.011 of delivering a different panel**, and so do all five BRCA
mRNA runs in the sense that their tolerance is only 0.008. The two extremes are
GBM seed 5, where a 7-feature panel missed by 0.0037 and 99 features were
delivered instead, and BRCA seed 1, where a 16-feature panel cleared by 0.0024
and was delivered instead of 186.

An earlier version of this section put that figure at 5 of 15 and described OV
seed 3 as a knife-edge. Both were wrong, and the second was the wrong way round:
OV seed 3's Step 3 panel sat 0.0034 below the top score inside a 0.0231 band, so
it cleared comfortably, with 0.0197 to spare. A small gap to the best score means
the short panel won easily; it is a small *slack* that means the decision was
close. The two were conflated. The rule now reports both quantities
(`decision_tolerance`, `decision_slack`, `closest_excluded`, `close_call`), so
this can be read off a run rather than reconstructed.

**Step 3 is the volatile component.** Its score is about twice as variable
across seeds as the best step's, range 0.0537 against 0.0318 on GBM and 0.0628
against 0.0311 on OV, and its gap to the top runs from 0.0059 to 0.0457 on GBM
and 0.0034 to 0.0609 on OV. A gap moving across a range of 0.04 to 0.06,
against a band 0.021 to 0.034 wide, is what the gate converts into a tenfold
jump in the size of the deliverable.

This also explains why BRCA is the stable cohort, though not why anyone should
be reassured by it. Step 3's panel there sits within 0.0093 of the best step on
every seed and tops the table on one, so the gate is never close to excluding it
and the delivered step never moves. The first version of this paragraph called
that stability earned on the data rather than granted by a wide band. Section
10.7 since measured it: scored on samples that did not select it, the same panel
loses 0.0145 to 0.0523 on all five seeds. The gate is consistent here because
the score is consistently flattering, which is a worse failure than the moving
gate on GBM and OV, since nothing in the run signals it. A stable choice made
from a biased comparison is still a biased choice.

### 10.6 Step 3 is not rare on real data

Section 6 reports that **Step 3 fired in 1 of 55 synthetic runs**, because
Steps 1 and 2 leave a mean of 8 features there and the step self-skips below
`MIN_FEATURES_FOR_RFECV = 30`. That is correct for synthetic data and does not
carry to these cohorts. Step 2 leaves 93 to 116 features on every GBM and OV
run, so **the gate opened in 15 of 15 cohort runs**, and Step 3 determined the
delivered panel in 10 of them, including all five BRCA seeds.

The description "the shipped pipeline is effectively Step 1 to Step 2" is a
property of the synthetic benchmark, not of the method. On a layer whose Step 2
output is wide, the pipeline is three steps and the third one decides.

**And the direction is the opposite of what the feature count suggests.** On
BRCA mRNA, 11,343 features, Step 2 leaves 22 to 25, below the gate, so Step 3
self-skipped in all five seeds and Step 2 was recommended every time. On BRCA
miRNA, 286 features, Step 2 leaves 179 to 192 and Step 3 is recommended every
time. The wide layer ends with the narrower Step 2 output, because regularisation
on 11,343 correlated features prunes far harder than on 286. Whether Step 3 runs
depends on the layer, and not monotonically on its width.

Which also means the layers where Step 3 decides are exactly the layers where
section 10.7 finds it should not have. Step 3 determined the delivered panel in
10 of the 15 GBM and OV runs and in all 5 BRCA miRNA runs, and on all 15 it is
the weaker panel when scored on samples that did not select it, 14 of 15 times
measured directly.

### 10.7 Ranking the steps on held-out folds fixes it

Sections 10.4 and 10.5 diagnose the moving panel size as a gate problem: Step
3's score swings 0.054 to 0.063 across seeds against a band 0.021 to 0.034
wide, so the gate converts that swing into a tenfold jump in what is delivered.
Two repairs were tried and both failed, and the way they failed located the
actual defect. Nine alternative tolerance estimators were replayed on the
recorded comparison tables and every one either reproduced the same switches or
broke a cohort that had been stable. A fixed budget (`parsimony_auc_budget`,
0.065) removed every switch and cost held-out AUC to do it.

What the second attempt exposed is that the score being compared is biased. On
OV the composite score put Step 3's panel 0.033 to 0.061 below the best; on the
held-out test split the same panels were 0.081 to 0.122 below, two to three
times worse. Every panel is scored on the samples its own features were selected
from, so the score flatters the most aggressively selected panel, and a gate
cannot be fixed while its input leans toward one side of the decision.

`enable_holdout_ranking` ranks the steps on folds carved out of the training
split, so no panel is scored on the rows that selected it. It was off by default
on the evidence in section 8, which is synthetic, and where Step 3 fires once in
55 runs. Predictions were registered in
`PREREGISTRATION_HOLDOUT_RANKING_ON_COHORTS.md` before it was run here. GBM and
OV miRNA first, same protocol, five seeds, with the budget arm shown beside them
because it forces Step 3 on every run and so supplies the other half of the
comparison; BRCA miRNA was added afterwards and is the third block.

| Cohort | Ranking | Steps chosen | Sizes | Mean test AUC | Recurrent | Kuncheva |
|---|---|---|---:|---:|---:|---:|
| GBM miRNA | derived band, default | 3,3,2,3,2 | 8 to 99 | 0.8679 | 10/134, 7% | 0.264 |
| | budget 0.065, forces Step 3 | 3,3,3,3,3 | 5 to 11 | 0.8510 | 5/14, 36% | **0.688** |
| | **held-out folds** | 2,2,2,2,2 | 93 to 113 | **0.8757** | 60/177, 34% | 0.422 |
| OV miRNA | derived band, default | 2,2,3,3,2 | 9 to 116 | 0.8852 | 14/134, 10% | 0.244 |
| | budget 0.065, forces Step 3 | 3,3,3,3,3 | 6 to 14 | 0.8253 | 3/24, 12% | 0.430 |
| | **held-out folds** | 2,2,2,2,2 | 110 to 116 | **0.9093** | 107/137, 78% | **0.794** |
| BRCA miRNA | derived band, default | 3,3,3,3,3 | 16 to 19 | 0.9107 | 12/29, 41% | **0.673** |
| | **held-out folds** | 2,2,2,2,2 | 179 to 192 | **0.9347** | 162/243, 67% | 0.447 |

BRCA needs no budget arm: the derived band already chose Step 3 on all five
seeds, so the default arm *is* the short-panel arm there.

Panel sizes are what each run delivered. *Recurrent* counts the delivered
panels' features appearing in at least four of the five seeds, over the distinct
features the five runs produced between them. The test split is a function of
the seed alone, so a given seed sees the identical split in all three arms, and
the three rows of a cohort are a paired comparison on the same held-out samples.

**It delivers one step on all five seeds on all three cohorts, and gains AUC on
all three.** Mean held-out AUC rises 0.0078 on GBM, 0.0241 on OV and 0.0240 on
BRCA, against the budget's losses of 0.0168 and 0.0599. The registered
prediction was that it would cost nothing; it was not predicted to pay.

**The bias and the instability were one problem, not two.** The pre-registration
predicted that removing the bias would leave the switching in place, because
Step 3 returns a differently constituted panel on every seed and honest ranking
does not make it deterministic. That prediction failed, and the reason is that
the switching was never Step 3 moving across a fixed line. It was a short panel
the training-split score flattered, drifting across the line on some seeds and
not others. Scored on samples that did not select it, it is not eligible on any
seed, and the choice stops moving.

**Step 2's panel beats Step 3's on 14 of 15 runs once scored honestly.** Taking
the short-panel arm as Step 3 and the holdout arm as Step 2, on the same fifteen
splits. The short-panel arm is the budget arm on GBM and OV, where the default
band sometimes chose Step 2, and the default arm on BRCA, where it never did:

| Cohort | Seed | Step 3 | Step 2 | Step 2 minus Step 3 |
|---|---:|---|---|---:|
| GBM miRNA | 1 | 10 f, 0.8875 | 113 f, 0.9029 | +0.0154 |
| | 2 | 8 f, 0.8497 | 101 f, 0.8779 | +0.0281 |
| | 3 | 5 f, 0.8400 | 93 f, 0.8698 | +0.0298 |
| | 4 | 11 f, 0.8444 | 111 f, 0.8399 | **-0.0045** |
| | 5 | 7 f, 0.8336 | 99 f, 0.8880 | +0.0543 |
| OV miRNA | 1 | 8 f, 0.7636 | 110 f, 0.8602 | +0.0966 |
| | 2 | 7 f, 0.8502 | 116 f, 0.9314 | +0.0811 |
| | 3 | 14 f, 0.8670 | 111 f, 0.9120 | +0.0451 |
| | 4 | 9 f, 0.8406 | 113 f, 0.9160 | +0.0753 |
| | 5 | 6 f, 0.8053 | 116 f, 0.9269 | +0.1217 |
| BRCA miRNA | 1 | 16 f, 0.8874 | 186 f, 0.9398 | +0.0523 |
| | 2 | 16 f, 0.9088 | 192 f, 0.9254 | +0.0166 |
| | 3 | 17 f, 0.9149 | 192 f, 0.9294 | +0.0145 |
| | 4 | 19 f, 0.9264 | 186 f, 0.9476 | +0.0212 |
| | 5 | 16 f, 0.9161 | 179 f, 0.9314 | +0.0153 |

Mean +0.0442, median +0.0298, one run out of fifteen going the other way by
0.0045. Per cohort the mean is +0.0246 on GBM, +0.0840 on OV and +0.0240 on
BRCA. On all three layers the honest reading is that Step 3's further cut was
removing signal, and that the recommendation rule was not the thing at fault: it
was being handed a score that made a worse panel look admissible.

**BRCA seed 4 is the cleanest single demonstration of the bias in this
document.** On the training split Step 3's panel *topped the table*, gap to the
best step 0.0000, so no tolerance setting of any width could have declined it.
On the held-out split the same panel lost 0.0212 to the Step 2 panel it had
beaten. Across BRCA's five seeds the training score put Step 3 between 0.0000
and 0.0093 behind the leader while its real penalty was 0.0145 to 0.0523, so the
score understated the deficit by a factor of two to fifteen. A rule reading that
score cannot arrive at the right answer, which is the point of this section.

**Section 8's nested CV already pointed this way, and it also says the finding
does not cover every miRNA layer.** Those runs scored each step's panel on
folds held out of selection, independently of this experiment and at different
settings. Step 3's panel came in 0.011 below using all features on GBM miRNA
and 0.011 below on OV miRNA, the two cohorts here, and 0.003 *above* on LGG
miRNA. LGG was not run in this experiment, and on the evidence there its short
panel is not paying the same penalty. The claim is therefore about GBM and OV
miRNA, not about narrow layers in general.

**The cost is the parsimony, and it is all of it.** The deliverable goes from 8
to 99 features up to 93 to 113 on GBM and 110 to 116 on OV. That is
reproducible, more accurate, and not an assay panel. A 113-feature panel from a
286-feature layer is a 2.5-fold reduction, against the 14-fold to 540-fold
reductions section 8 reports elsewhere.

**And it is not uniformly more stable in content.** On OV it is, by a wide
margin on every metric, 0.244 to 0.794 Kuncheva and a recurrent set of 107 of
137 features against 14 of 134. On GBM it beats the default, 0.264 to 0.422, but
it is still below the 0.688 that taking Step 3's own panel on every seed
achieves. The overlap coefficient also falls on GBM, 0.917 to 0.665, and that
number should not be read as a loss: the default arm's 0.917 was measured
between panels of 8 and 99 features, where the short panel is close to a subset
of the long one and the coefficient divides by the smaller of the two.

**BRCA miRNA was the hedge, and the hedge did not survive.** An earlier version
of this section had GBM and OV only, and argued that BRCA was probably different:
Step 3 won all five seeds there by 0.0000 to 0.0093 rather than the 0.0034 to
0.0609 seen elsewhere, so its short panel looked competitive rather than merely
flattered. It was flattered. Run under held-out ranking it loses on all five
seeds by 0.0145 to 0.0523, and the small gaps were the bias rather than the
evidence. The layer that looked like the counter-example turned out to be the
clearest case, because its panel was the shortest and its training score the most
confident.

**On BRCA the reproducibility gain is mostly panel width, and the chance-corrected
index says so.** Raw agreement rises, overlap coefficient 0.721 to 0.823 and
Jaccard 0.537 to 0.679, and the recurrent set goes from 12 of 29 features to 162
of 243. But Kuncheva *falls*, 0.673 to 0.447, and that is the honest number here:
it corrects for the agreement two random panels of the same size would reach, and
a 179-to-192 feature panel is 63% to 67% of the whole 286-feature layer, so
overlapping heavily is close to unavoidable. Compare OV, where Kuncheva rose
0.244 to 0.794 on panels of the same width, which is a real gain in content
agreement rather than an arithmetic one. So the reproducibility case for held-out
ranking is strong on OV, moderate on GBM, and on BRCA it rests on the AUC and on
the step choice no longer moving, not on the panels agreeing more than width
alone would predict.

**Two claims this does not reach, stated because an earlier draft of this
section said it did.** Section 5.6's marker enrichment is measured on BRCA
merged and BRCA mRNA, where Step 2 leaves 19 to 20 features, Step 3 self-skips
below the gate and the ranking has no narrow-versus-wide choice to get wrong.
And section 10.1's recurrent-set results, the PAM50 enrichment on BRCA mRNA and
mir-4728 on BRCA miRNA, are measured on the last completed step from every seed,
which is the same panel whichever way the steps are ranked. That is now checked
rather than argued: the BRCA miRNA last-step panels in the holdout arm are
identical to the default arm's on sizes, core, union, recurrent set and Kuncheva
index, as they must be, since the ranking chooses between panels and does not
produce them. Neither claim is conditional on this. What is conditional is the
delivered panel length on the narrow layers, which is section 5.2's parsimony
claim and not section 5.6's biology claim.

**The 10-fold benchmark in section 5.5 already shows the pattern, on four more
layers.** Against the best of eight methods, SelectOmics concedes 0.0334 AUC on
BRCA miRNA with 13 features against LASSO's 109, and 0.0524 on COAD miRNA with
14 against 90, while on the merged matrices it concedes 0.0104 and 0.0166. The
narrow miRNA layers are where its short panel costs the most AUC, measured
against other methods rather than against its own Step 2, and that is the same
direction this experiment measures directly.

### 10.8 How the registered predictions fell

- **S1, the core is a minority of the panel: HOLDS on all four cohort layers**,
  at 42% of the mean panel on BRCA miRNA, 17% on BRCA mRNA, 14% on GBM and 8% on
  OV. It is contradicted on the synthetic tier, where the core is 83%.
- **S2, seed variation is smaller than data variation: HOLDS.** Fixing the
  split raises the synthetic core from 8 to 10 of the 10 planted features.
  Step 3 never runs on that matrix, so both arms report the Step 2 panel and
  the comparison is like for like.
- **S3, what recurs is what is real: FAILS as registered.** On Arm A, single
  seeds already reach precision 1.000, so intersecting cannot improve precision
  and costs recall, 0.96 down to 0.80. On Arm B it does meet the criterion,
  0.945 up to 1.000 with recall unchanged at 1.000, so intersecting seeds pays
  only when the split is held fixed. The registered arm is A, so the
  prediction fails, and "run several seeds and keep the intersection" is not
  supported by the synthetic evidence.

  Real data since pointed the other way, and the honest position is that S3
  failed on the tier it was registered on and the idea behind it survived
  elsewhere. On BRCA mRNA the recurrent set is 62% PAM50 genes against 10% for
  the features that did not recur (section 10.1). Recurrence does track
  biological relevance there, which is what S3 was reaching for. The synthetic
  failure stands because its precision was already 1.000, leaving nothing for
  recurrence to add.

### 10.9 Can the instability be bought off? Five things that should have helped

Everything above measures the problem. This measures five attempts to fix it,
pre-registered in `PREREGISTRATION_VARIANCE_REDUCTION.md` with the predictions
written before any arm ran. Three of them were settings this benchmark had
been running below the package's own defaults, which raised the fair objection
that the criticism in this section was measured on an under-powered
configuration.

It was not, and the answer is sharper than "more averaging does not help".
Four of the five move no measure past its own five-seed interval on either
cohort. The fifth does, on both, and still loses the comparison: run the same
way, LASSO and elastic net become almost perfectly reproducible, so equalising
the protocol widens the gap instead of closing it. It is the only one that changes which samples
select rather than which models do the selecting, and it was not reachable
from the package's public API until this section was written. One of the other
four helps on one cohort and harms the other, for a reason that turns out to
be a threshold in Step 3 rather than anything statistical.

| Arm | What changed | GBM recurrent % | GBM Kuncheva | OV recurrent % | OV Kuncheva |
|---|---|---|---|---|---|
| baseline | `n_consensus_models` 5 | 35.7 | 0.688 | 12.5 | 0.430 |
| `m10` | 10, the package default | 38.5 | 0.626 | 14.8 | 0.406 |
| `m25` | 25 | 19.4 | 0.532 | **22.2** | **0.500** |
| `t50` | `quick_tune_iterations` 50 | 35.7 | 0.688 | 12.5 | 0.430 |
| `armB` | one split in every seed | 57.1 | 0.817 | 33.3 | 0.672 |
| **`armC`** | **every row selects** | **62.5** | **0.844** | **52.9** | **0.809** |

**At the package default of 10, more models does nothing.** Three of
the four set-similarity measures fall on both cohorts: Kuncheva by 0.062 and
0.024, mean Jaccard by 0.046 and 0.020, mean overlap by 0.145 and 0.027. The
recurrent fraction rises 2.7 and 2.3 points and the trustworthy share 10.5 and
7.6, and not one of the ten comparisons separates on the five-seed intervals of
section 10.2. The split between the two families is the thing to read: the
recurrent fraction divides by the union of the five panels and the trustworthy
share by the mean panel length, so both can rise when panels or unions shrink
without any two seeds agreeing more, while Kuncheva, Jaccard and the overlap
coefficient compare panels against each other. When the length-normalised pair
rises and all three similarity measures fall, the panels did not become more
alike. Quoting only the favourable pair would have read as a win.

**More tuning cannot help, by construction.** At five times the tuning budget
every stability index is identical to the baseline to the last decimal, and
the panels themselves are **bit-identical on 10 of 10 seeds across both
cohorts**. `quick_tune_iterations` tunes the pipelines that *score* a panel.
The models that *select* never see them: `_build_stage_model(algorithm, stage,
seed, colsample, device, n_jobs)` in Step 2 and `_build_rfecv_estimator(
algorithm, seed, device, n_jobs)` in Step 3 take explicit parameters, and
`tuned_pipelines` is read in those modules only to recover the XGB device. The
exact zeros are the correct answer rather than a measurement failure.

That does not make the budget inert for a user, and the way it is not is a
hazard rather than a help. Held-out AUC moved on 4 of 5 GBM seeds, by up to
0.0341, because the scoring models are the tuned ones. On GBM seed 2 the extra
tuning flipped the recommendation from Step 3 to Step 2, which replaced an
8-feature delivered panel with a 101-feature one. The step sequence went from
Step 3, 3, 2, 3, 2 to Step 3, 2, 2, 3, 2, so tuning moved the step choice
without making it any more consistent.

**At 25 models the two cohorts disagree, and a threshold explains why.** On OV
every index improves: recurrent fraction 12.5% to 22.2%, Kuncheva 0.430 to
0.500, mean Jaccard 0.294 to 0.359, mean overlap 0.557 to 0.626, trustworthy
share 34.1% to 54.1%, with the panel a feature shorter at 7.4 and held-out AUC
flat at -0.0019. On GBM every index falls: recurrent fraction to 19.4% and
Kuncheva to 0.532.

The mechanism is visible in what 25 models does to Step 2. It tightens it on
all ten seeds, from 93 to 116 features down to 29 to 89, which is the setting
working as intended, and the final panel gets shorter on 9 of the 10. The
exception is GBM seed 5, where Step 2 landed on exactly 29. Per-seed panel
lengths on GBM are `[10, 8, 5, 11, 7]` at the baseline and `[8, 8, 5, 9, 29]`
at 25 models: four seeds tighter, one quadrupled. Tracing that seed through
the steps:

| GBM seed 5 | Step 2 output | Step 3 output | Step 3 CV AUC |
|---|---|---|---|
| 5 models | 99 | 7 | 0.8332 |
| 25 models | 29 | 29 | 0.885, identical to Step 2 |

Agreement across 25 models tightened Step 2 from 99 features to 29, which is
the setting working as intended. But `MIN_FEATURES_FOR_RFECV` is 30 and Step 3
skips outright below it, returning its input unchanged. Step 2 landed one
feature under the gate, Step 3 switched itself off, and the panel came out at
29 features instead of 7. **A stricter Step 2 produced a final panel four times
longer and markedly less reproducible, through a cliff at 29 against 30.** The
gate's rationale is sound in isolation, that a panel this narrow has been
filtered to near-purity so recursive elimination would cut true features rather
than noise, and the flaw is that crossing it is invisible and discontinuous:
two configurations one feature apart deliver 7 features and 29.

OV is the control, and a clean one: its Step 2 outputs at 25 models are 80, 88,
79, 89 and 86 features, so no seed comes near the gate, Step 3 ran on all five
and every panel came out shorter. That is why the same setting improves OV and
wrecks GBM.

How much of GBM's damage is the gate? Dropping seed 5 from both arms, which
keeps the comparison like for like, the baseline reads 53.8% recurrent and
Kuncheva 0.693 against 50.0% and 0.660 at 25 models. So GBM's underlying
response to more models is mildly negative, -3.8 points and -0.033, and the
gate converts that into -16.4 points and -0.156. The gate accounts for most of
the damage but not all of it, and the honest reading is that the effect of
`n_consensus_models` is cohort-dependent rather than a general lever: it helps
OV, mildly hurts GBM, and does nothing at all on either at the package
default.

**Holding the split fixed is worth more than everything else combined.**
Installing one train/test split into every seed gains 21.4 and 20.8 points of
recurrent fraction, 0.129 and 0.242 of Kuncheva, 0.160 and 0.232 of mean
Jaccard, and 22.4 and 28.4 points of trustworthy share. Mean overlap is the
single exception, flat on GBM at -0.013 and up 0.182 on OV. Arm B's intervals
are also two to ten times narrower than the baseline's, recurrent 42.3 to 71.9
against 7.0 to 64.4 on GBM and trustworthy 79.2 to 87.5 against 24.6 to 97.4,
so fixing the split does not only raise the indices, it makes them measurable.

Not a width artefact. Arm B's panels are 1.4 and 2.4 features longer, and
longer panels agree more by chance, but at these lengths the width-matched null
of section 10.2 gives 0.0039% against 0.0024% on GBM and 0.0063% against
0.0030% on OV. The correction is thousandths of a point on gains above 20.

Two things this does not say. The registered prediction V4 asked for separation
on the five-seed intervals and does not get it, missing by 0.004 on OV's
Kuncheva and 0.001 on OV's Jaccard; the obstruction is the baseline's width,
not Arm B's, and a test that cannot resolve a 21-point shift was mis-specified.
And `--fixed-split` pins only which rows are held out. The folds are rebuilt per
seed, and the tuning draws and replicate bootstraps still move with the seed, so
Arm B's residual churn, Kuncheva 0.817 and 0.672 rather than 1.0, includes
those. The gain is a lower bound on what the split contributes.

**Selecting on every row is the only arm whose gain clears its own error bars.**
Arm B pins one split into all five seeds, which already removes split variance
from the panel, so Arm C's structural advantage over it is just the 20% of rows
the split was excluding. That turns out to be worth a great deal. Against the
published baseline Arm C gains 26.8 and 40.4 points of recurrent fraction,
0.156 and 0.379 of Kuncheva, and 0.199 and 0.405 of mean Jaccard, and it is the
first arm in this section whose five-seed intervals separate from the
baseline's at all. Every other arm, Arm B included, separates on 0 of 5
measures on both cohorts.

| | GBM baseline | GBM Arm C | OV baseline | OV Arm C |
|---|---|---|---|---|
| Kuncheva | 0.688 [0.595, 0.781] | **0.844 [0.793, 0.895]** | 0.430 [0.294, 0.566] | **0.809 [0.682, 0.936]** |
| mean Jaccard | 0.544 [0.446, 0.642] | **0.743 [0.670, 0.816]** | 0.294 [0.184, 0.404] | **0.699 [0.517, 0.881]** |
| mean overlap | 0.864 [0.725, 1.003] | 0.907 [0.879, 0.935] | 0.557 [0.430, 0.684] | **0.879 [0.770, 0.988]** |
| recurrent % | 35.7 [7.0, 64.4] | 62.5 [50.5, 74.5] | 12.5 [-6.9, 31.9] | 52.9 [26.4, 79.5] |
| trustworthy % | 61.0 [24.6, 97.4] | 82.0 [64.7, 99.2] | 34.1 [-6.5, 74.6] | 80.4 [59.3, 101.4] |
| panel size | 8.2 | 12.2 | 8.8 | 11.2 |

Bold marks the rows whose intervals separate. The delete-one interval is a
normal approximation, so on the two length-normalised measures it runs past the
ends of their range at the baseline's widths; those bounds are reported as
computed rather than clipped, because clipping them would make the baseline
look better measured than it is.

**The comparators gain more from the same change, and that reverses the
comparison.** LASSO and elastic net had only ever been run on a split, so Arm
C's gain was never a like-for-like claim against them. Run the same way, every
row available to selection at the same five seeds, they do not merely improve.
They become almost exactly deterministic.

| every row selects | Kuncheva | recurrent % | panel | chance recurrence at that width |
|---|---|---|---|---|
| SelectOmics, GBM | 0.844 | 62.5 | 12.2 | 0.008% |
| LASSO, GBM | 0.997 | 100.0 | 88.8 | 4.1% |
| elastic net, GBM | 1.000 | 100.0 | 101.0 | 6.3% |
| SelectOmics, OV | 0.809 | 52.9 | 11.2 | 0.006% |
| LASSO, OV | 1.000 | 100.0 | 89.0 | 4.2% |
| elastic net, OV | 1.000 | 100.0 | 99.0 | 5.9% |

The comparators' panels are seven to eight times wider, and wider panels agree
more by chance, so the last column gives the width-matched null of section 10.2
at each width. At 4% to 6% it is nowhere near 100%, and the determinism is not
a length artefact. The same pattern holds on the three tiers where SelectOmics
has no all-rows arm: both comparators reach 0.99 to 1.00 on BRCA miRNA, BRCA
mRNA and the synthetic cohort, and separate from their own split-based arms on
5 of 5 measures in every case bar LASSO on synthetic, which was already at
0.920.

The mechanism is not subtle. Both comparators fit one penalised logistic
regression on the whole matrix and threshold its coefficients at their mean.
That is a convex problem with a single optimum, so a fixed design matrix gives
one answer, and the seed reaches nothing but the solver's coordinate ordering.
**Their instability in section 10.2 was the split, all of it.** SelectOmics is a
resampling consensus procedure whose seed drives bootstrap row draws, CV folds,
tuning draws and tree seeds, and fixing the design matrix removes none of them.

So the honest reading of Arm C has two halves that point opposite ways. It is a
real improvement for SelectOmics, the only one of five configurations that
clears its own error bars. And it is a larger improvement for the methods
SelectOmics is being compared against, which reverses the comparison rather
than winning it: **on a like-for-like protocol SelectOmics is less reproducible
than LASSO and elastic net on both cohorts, and unambiguously so**, where
section 10.2's split-based comparison had reported the three methods
indistinguishable on GBM. The 60% recurrence ceiling was a property of the
protocol, and lifting the protocol lifts the comparators straight past it:
SelectOmics reaches 62.5% and they reach 100%.

What survives is narrower than the earlier draft of this section claimed, and
worth stating exactly. Selecting on every row is the right default for anyone
using SelectOmics, because it improves the panel at no cost to accuracy. It is
not an answer to the reproducibility criticism, because the criticism is
comparative and the comparison gets worse, not better, when both sides are run
the same way.

**The performance number steadies too, not only the panel.** With no held-out
set, performance comes from five-fold nested cross-validation, run here at the
same five seeds. Across those seeds the single held-out AUC moved with a
standard deviation of 0.0205 on GBM and 0.0413 on OV, ranging from 0.841 to
0.931 in OV's case. The nested estimate of the same quantity moved by 0.0101
and 0.0080, which is 0.49 and 0.19 times as much, while landing within 0.010 of
the held-out mean on both cohorts. The split was adding noise to the
performance figure as well as to the panel, and more of it.

The cost is panel length and runtime. Panels run 49% and 27% longer, 8.2 to
12.2 features and 8.8 to 11.2, and the nested estimate costs about five
validated runs in place of one.

**What follows from it.** The churn is in which samples were used to select, not
in the models doing the selecting, so no amount of averaging at the model stage
will fix it. Arm B cannot be shipped, because a user has one dataset and one
split. Arm C can, and as of this work it is the `select_on_all_data` setting.
It was not reachable before: `test_size` is validated to the open interval
(0, 1), so a zero-size test set was refused, and `enable_nested_cv` adds an
estimate on top of the ordinary run without changing where the delivered panel
comes from. An earlier draft of this section recommended that flag for exactly
this purpose and was wrong about what it does. The setting now requires nested
CV to be on, because a panel selected on everything with no generalisation
estimate behind it is a worse run than the one it replaces.

**And the averaging claim is no longer conditional.** The sentence above, that
no amount of averaging at the model stage will fix it, was argued from Arm A,
where more models might simply have been drowned out by the split moving
underneath them. Arm C stops the split moving, so the argument was registered
as a prediction and tested: 10 and 25 consensus models on every row, both
cohorts, the same five seeds (section 11 of the pre-registration, V9 to V11).

| cohort | models | Kuncheva | recurrent % | panel |
|---|---|---|---|---|
| GBM miRNA | 5 | 0.844 | 62.5 | 12.2 |
| GBM miRNA | 10 | 0.804 | 64.7 | 11.8 |
| GBM miRNA | 25 | **0.868** | 71.4 | 11.2 |
| OV miRNA | 5 | **0.809** | 52.9 | 11.2 |
| OV miRNA | 10 | 0.789 | 60.0 | 10.4 |
| OV miRNA | 25 | 0.784 | 56.2 | 10.0 |

**V9 fails.** The Kuncheva index was predicted to rise at both settings on both
cohorts and rises in 1 of 4 cells. No interval separates from Arm C's in any of
the four. The two measures disagree because the panels get shorter as models
are added, 12.2 to 11.2 and 11.2 to 10.0: the recurrent percentage is not
corrected for panel width and rises with the shortening, while the Kuncheva
index is corrected and does not. Read the corrected one.

**V11 holds.** The best of the six cells is 0.868, against the 0.99 to 1.00 the
comparators reach on the same rows. Averaging does not close the gap even when
it is given the fixed design that made the comparators deterministic.

**V10 fails, and the mechanism it named is not involved.** It was registered
against the per-step validation table, which `select_on_all_data` switches off,
so it could not be read at first; `seed_stability.run_seed` now records each
step's output size directly instead, for every arm. Re-running the one seed
whose panel lengthens at 25 models, OV seed 5, reproduces the published panels
of 10 and 12 exactly, and Step 2's output is **107 features, not 29 to 31**.
The Step 3 entry gate is 30, so both runs cleared it by three to four times and
the cliff was never approached.

What happens instead is milder. More replicates make unanimity at Step 2 a
stricter test, so Step 2 returns 121 features at 5 replicates and 107 at 25.
Step 3 then relaxed to the same agreement in both runs, 0.6, and at that level
12 of the 107 cleared the bar where only 10 of the 121 had, 11.2% against 8.3%.
The smaller candidate set is the one Step 2 was more confident about, and Step 3
agrees about a larger share of it, so the longer panel is not a gate artefact
and is not less well supported: it is 12 features at 60% agreement from a purer
pool against 10 at the same 60% from a more dilute one. The non-monotonicity in
panel length is real; the non-monotonicity in panel quality this prediction
implied is not. The Step 3 gate cliff is a separate question this seed does not
speak to.

So "more models does nothing" is now a general claim about this package rather
than one contingent on the split: it was tested with the split's contribution
removed, and it still does nothing. `n_consensus_models` is not the lever at
either setting of `select_on_all_data`.

**One measurement in this document is affected by a related confound**, recorded
here because it is a property of the package rather than of the experiment. Each
step reports its cross-validated AUC as the **best** of its `n_consensus_models`
pipelines, not their average: all three steps end with
`max(results, key=mean_auc)`. The n pipelines are exchangeable, same algorithm,
same hyperparameters, same data, differing only in seed, so none of them is
genuinely better than the others and the largest of their cross-validated AUCs
is the luckiest rather than the best. Measured on these two cohorts by
evaluating 25 replicates and resampling from them, the replicate spread is
0.0115 and 0.0089 of AUC, and reporting the maximum inflates the figure by
**0.0137 and 0.0100 at the default 5 models, 0.0171 and 0.0133 at 10, and
0.0199 and 0.0164 at 25**, which is 1.1 to 1.8 standard deviations of that
spread. Since this is the training term the generalisation gap is measured
from, a larger `n_consensus_models` widens the reported gap on its own, which
is what the m25 arm above shows.
Nothing is selected by it: `consensus_result` is a reporting object, and no
model built in that loop is carried into selection, so the maximum buys no
downstream benefit to offset the bias. The unbiased choice is the mean over
replicates with its spread, which is what `bestofn_probe.py` reports. It does **not** decide which step wins:
`build_recommendation` ranks on `comparison_df`, which re-evaluates each panel
with a single model, so the one-standard-error rule never sees the maximum.
Held-out test AUC is scored once on rows no model saw and is unaffected.

### 10.10 What to do about it

- **The samples are the lever, not the models. Set
  `select_on_all_data=True`.** Section 10.9 measures five attempts to buy
  reproducibility back. Raising `n_consensus_models` to the package default or
  past it does nothing or harm, and raising `quick_tune_iterations` cannot
  reach the panel at all. What works is letting every row select: the
  recurrent fraction goes from 35.7% to 62.5% on GBM miRNA and 12.5% to 52.9%
  on OV, and it is the only one of the five whose five-seed intervals separate
  from the baseline's, on 2 of 5 measures and 3 of 5. The setting requires
  `enable_nested_cv`, which then supplies the performance estimate in place of
  the held-out split and is itself the steadier number across seeds. Expect a
  panel around 30% to 50% longer and about five validated runs in place of one.
  Set it because it improves the panel at no cost to accuracy, not because it
  answers the reproducibility comparison: run the same way, LASSO and elastic
  net reach 0.99 to 1.00 agreement against SelectOmics's 0.81 to 0.84, so the
  comparison gets worse when both sides are equalised (section 10.9).
- **Inverting the consensus rule does not help, and the floor is a live
  defect.** Deciding what to drop rather than what to keep was tested on four
  tiers and five seeds and recorded in `CONSENSUS_RULE_POLARITY.md`. Across
  replicates the two framings are the same set by arithmetic, asserted 100
  times without firing. Across the two regularization stages the inversion is a
  real change and not an improvement: paired by panel size it loses 3 of 4
  cells on an additive synthetic scenario, wins 2 of 4 on an interaction one,
  and its worst cell is 0.136 of F1 behind, the largest gap either way. It is a
  steeper rule rather than a better one. The premise behind the question also
  fails on both: at unanimity the strict rule already holds 66% and 84% of the
  planted features at perfect precision, and relaxing it to a single vote buys
  the rest for 0.441 and 0.826 of precision.
- **`min_consensus`, not `min_features_floor`, is what decides the panel on
  narrow data, and the earlier claim here was wrong.** An earlier version of
  this list reported the floor walking past the best rung and costing 0.441
  and 0.704 of precision. That figure came from a harness that reimplemented
  the landing rule and omitted `min_consensus`, which Step 2 passes through at
  its default of 0.4: with 5 models the descent stops at 2 of 5 and never
  reaches the bottom rung the claim was built on. Corrected, the package
  delivers the best rung available on the additive scenario, at precision
  1.000, recall 1.000 and Kuncheva 1.000 on all five seeds, and one rung
  looser on the interaction scenario, at a cost of 0.164 of precision and
  0.159 of agreement. The outcome is reported as `consensus_limited` in both
  cases, which is the package saying the floor could not be met at an
  acceptable agreement level, so it was telling the truth all along.
  `min_consensus=0.6` recovers the best rung on the interaction scenario.
  `CONSENSUS_RULE_POLARITY.md` section 7 carries the correction in full.
- **One real weakness in the floor rule was found and fixed.** The ladder
  stopped at the first rung at or above the floor with no bound on the
  overshoot, so a floor falling in a gap between rungs could be exceeded
  without limit: with the brake off, a floor of 15 landed on a rung of 57
  where the rung above held 12. `relax_consensus_intersection` now takes the
  rung nearest the floor, bounds the shortfall at half the floor, and reports
  `floor_nearest` when it stops short by design. With the brake off this
  raises precision by 0.117 and 0.539 on the two scenarios; at the shipped
  defaults it changes nothing on any of the four tiers, because the brake
  binds first. It is a correctness fix for `min_consensus=None`, not a change
  to a default run.
- **Report the seed.** On these cohorts it is part of the result.
- **Treat a single run's panel as provisional, and prefer the recurrent set.**
  The features appearing in at least four of five seeds number 12 of 29 on BRCA
  miRNA, 5 of 14 on GBM, 3 of 24 on OV and 8 of 70 on BRCA mRNA. On BRCA mRNA
  that set is 62% PAM50 genes against 10% among the features that did not recur,
  so five seeds and an intersection buys relevance as well as reproducibility.
  The cost is recall: on synthetic data, intersecting dropped it from 0.96 to
  0.80 with precision already at 1.000 and nothing to gain.
- **If the step choice moves between seeds, set
  `enable_holdout_ranking=True`.** It ranks the steps on folds held out of
  selection, and on GBM and OV miRNA it delivered one step on all five seeds
  while gaining 0.0078 and 0.0241 mean held-out AUC (section 10.7). The price is
  the short panel: 93 to 116 features instead of 5 to 14. Use it when a
  reproducible, accurate panel is the deliverable; do not use it when Steps 1
  and 2 already leave a short panel, where section 8 shows it does harm.
- **Do not take the last step instead of the recommendation on these two
  layers.** An earlier version of this list suggested it, on the grounds that
  Step 3's own panel is smaller and more reproducible than the delivered one,
  Kuncheva 0.688 and 0.430 against 0.264 and 0.244, and noted that its held-out
  AUC had not been measured. It has been measured since, and it is worse: Step
  3's panel loses to Step 2's on 14 of 15 GBM, OV and BRCA miRNA runs, by a mean
  of 0.044 and up to 0.122 (section 10.7). The advice was wrong because it rested on
  reproducibility alone while the accuracy column was missing. BRCA miRNA was the obvious candidate for an exception,
  because Step 3 wins every seed there by 0.0000 to 0.0093, and it is not one:
  measured the same way it loses on all five seeds by 0.0145 to 0.0523. LGG
  miRNA is the only remaining candidate, on the indirect evidence of section 8,
  and it has not been checked. Check against Step 2's output on held-out samples
  rather than inferring it from the Kuncheva index or from a small gap on the
  training split.
- **Watch for a Step 2 panel just under 30 features.** `MIN_FEATURES_FOR_RFECV`
  is 30 and Step 3 skips outright below it, so a Step 2 output of 29 is passed
  through whole while 30 is narrowed. On GBM seed 5 at 25 consensus models that
  cliff delivered 29 features where the same seed at 5 models delivered 7
  (section 10.9). Any change that tightens Step 2, more models or a higher
  agreement floor, can therefore make the delivered panel longer rather than
  shorter. If a run reports Step 2 at 25 to 30 features and Step 3 skipped,
  that is the cliff and not a property of the data.
- **A panel of 90 or more from a 286-feature layer means the gate closed.** That
  is a signal to run the step comparison honestly, not a verdict on the panel:
  on GBM and OV those wide panels turned out to be the better ones.
- **Do not read a small AUC difference on these cohorts as real.** The seed
  alone moves held-out AUC by 0.044 on GBM, 0.039 on BRCA and 0.091 on OV. For
  scale, every gap between the best method and SelectOmics in section 5.1 is
  smaller than all three except methylation's 0.032, a layer where no method
  finds signal, and the rest run from 0.0006 to 0.012. A ranking decided by
  margins of that size on a single seed is not measuring the method.

### 10.11 Reproducing

```bash
# from package/benchmarks/
python seed_stability.py --tier synthetic
python seed_stability.py --tier synthetic --fixed-split
python seed_stability.py --tier brca_mirna
python seed_stability.py --tier gbm_mirna
python seed_stability.py --tier ov_mirna
python seed_stability.py --tier brca_mrna     # about 55 min per seed
python seed_stability.py --report

# the LASSO and elastic-net arms of section 10.2, same protocol
python comparator_seed_stability.py --tier synthetic
python comparator_seed_stability.py --tier brca_mirna
python comparator_seed_stability.py --tier gbm_mirna
python comparator_seed_stability.py --tier ov_mirna
python comparator_seed_stability.py --tier brca_mrna
python comparator_seed_stability.py --report

# the held-out ranking arms of section 10.7, and the budget arm beside them
python seed_stability.py --tier gbm_mirna --holdout   # about 6x a normal seed
python seed_stability.py --tier ov_mirna   --holdout
python seed_stability.py --tier brca_mirna --holdout  # about 35 min per seed
python seed_stability.py --tier gbm_mirna --budget 0.065
python seed_stability.py --tier ov_mirna  --budget 0.065

# the five variance-reduction arms of section 10.9
python seed_stability.py --tier gbm_mirna --models 10    # about 25 min per seed
python seed_stability.py --tier ov_mirna  --models 10
python seed_stability.py --tier gbm_mirna --fixed-split  # about 2 min per seed
python seed_stability.py --tier ov_mirna  --fixed-split
python seed_stability.py --tier gbm_mirna --tune 50
python seed_stability.py --tier ov_mirna  --tune 50
python seed_stability.py --tier gbm_mirna --models 25    # about 28 min per seed
python seed_stability.py --tier ov_mirna  --models 25    # about 45 min per seed
python seed_stability.py --tier gbm_mirna --all-data     # about 9 min per seed
python seed_stability.py --tier ov_mirna  --all-data     # about 8 min per seed

# the model sweep on top of the all-data arm, section 11's V9 to V11
python seed_stability.py --tier gbm_mirna --all-data --models 10
python seed_stability.py --tier ov_mirna  --all-data --models 10
python seed_stability.py --tier gbm_mirna --all-data --models 25
python seed_stability.py --tier ov_mirna  --all-data --models 25

# the like-for-like half: the same comparators on the same rows, which is what
# turns an improvement over SelectOmics's own baseline into a comparison
python comparator_seed_stability.py --tier gbm_mirna --all-data
python comparator_seed_stability.py --tier ov_mirna  --all-data
python comparator_seed_stability.py --tier brca_mirna --all-data
python comparator_seed_stability.py --tier synthetic  --all-data
python comparator_seed_stability.py --tier brca_mrna  --all-data   # about 18 min per seed
python allrows_comparison.py

# the best-of-n inflation measured in 10.9: 25 exchangeable replicates per cohort
python bestofn_probe.py

# consensus to drop against consensus to keep, four rules at every rung from
# shared fits; the write-up is CONSENSUS_RULE_POLARITY.md
python consensus_rule_sweep.py --tier synthetic
python consensus_rule_sweep.py --tier synthetic_interaction
python consensus_rule_sweep.py --tier gbm_mirna
python consensus_rule_sweep.py --tier ov_mirna
python consensus_rule_report.py

# the performance half of the all-data arm: nested CV at the same five seeds,
# written to results_nested_seeds/ so --report keeps reading the published
# single-seed files beside it
for s in 1 2 3 4 5; do
  python nested_recommendation.py --dataset gbm_mirna --seed $s   # ~25 min each
  python nested_recommendation.py --dataset ov_mirna  --seed $s   # ~21 min each
done

python variance_report.py
```

Each seed is written as it completes and a seed already on disk is skipped, so
an interrupted run costs at most the seed in flight. Raw per-seed panels and
the validation table each choice was made from are in
`results_seed_stability/`. The panels are deterministic: every tier here was
run at least twice during development and returned identical panels each time.

---

## 11. Honest summary: when to use SelectOmics

**Use it when:**

- p is large and n is small. The advantage grows with p: F1 0.827 in the target
  regime, **0.915 at p >= 5000**, against 0.553 for the next-best.
- A short panel is the deliverable. 8 features from 2 000 on synthetic data, 18
  from 34 021 on real integrated data, at competitive AUC.
- False positives are expensive. Precision 0.970, and 5.8 false positives from
  pure noise against LASSO 53.6 and ElasticNet 180.0.
- The panel must be defensible. Every run reports the agreement level it
  achieved rather than one you asked for.

**Do not use it when:**

- n > p, or the signal is dense. It ranks fifth of eight there; a default
  ElasticNet scores 1.000 against its 0.729.
- Sensitivity is the objective. Recall 0.730 against LASSO 0.893 and ElasticNet
  1.000. It will miss true features.
- Runtime is binding. 124x SHAP on synthetic data, 29x LASSO on real integrated
  data.
- Reproducibility on real data is the requirement. Section 5.3 is the caveat:
  the synthetic stability lead does **not** transfer to LGG, where ElasticNet
  and LASSO are more stable on every layer.
- The panel must be identical between runs. Section 10: changing the seed alone
  leaves 12 of 29 features reproducible on BRCA miRNA, 5 of 14 on GBM, 3 of 24
  on OV and 8 of 70 on BRCA mRNA. Fix and report the seed, take the recurrent
  set over a single run's panel, and note that on BRCA mRNA the recurrent set is
  also where the PAM50 genes concentrate. Switching to LASSO or elastic net does
  not solve this: measured identically they recur at 23% to 58% (section 10.2).
  The *size* moving between 8 and 99 features on GBM is a separate and fixable
  defect, and `enable_holdout_ranking=True` fixes it (section 10.7), at the cost
  of the short panel. Note what that trade means here: on the narrow miRNA
  layers you can have a short panel or an accurate reproducible one, and on 14
  of 15 runs the short one was the worse of the two. One setting does reduce
  the feature-level churn substantially: `select_on_all_data=True` takes the
  recurrent fraction from 35.7% to 62.5% on GBM and 12.5% to 52.9% on OV, and
  is the only one of five attempts whose intervals separate from the
  baseline's (section 10.9). The other four change nothing or make it worse.
  But it does not close the gap to the comparators, it widens it: given the
  same rows, LASSO and elastic net are almost perfectly reproducible, because
  a convex penalised regression on a fixed design has one optimum and the seed
  reaches nothing that matters. All of their instability in section 10.2 was
  the split; little of SelectOmics's is.

**The five results that most constrain the claims:**

1. **Stability does not transfer.** Kuncheva 0.690 and first place on synthetic
   data; mid-table on real data. Parsimony transfers on the wide layers and
   stability does not, which is the short form; result 2 is the qualification,
   because on the 286-feature miRNA layers the parsimony did not transfer
   either.
2. **Whether the pipeline is two steps or three depends on the data, and on the
   narrow layers the third step was subtracting signal.** Step 3 fires in 1 of
   55 synthetic runs, because Steps 1 and 2 leave a mean of 8 features there and
   it self-skips below 30. On the MLOmics miRNA cohorts Step 2 leaves 93 to 116,
   so the gate opened in 15 of 15 runs and Step 3 determined the delivered panel
   in 10 of them, and in all 5 BRCA miRNA runs. Scored on held-out samples
   rather than on the samples that selected them, Step 2's panels beat Step 3's
   on **14 of 15** runs across those three layers, mean 0.044 AUC and up to
   0.122 (section 10.7). So the parsimony claim in section 5.2 holds on the wide
   layers, where Step 2 itself returns 18 to 25 features, and does not hold on
   any narrow layer measured, where the short panel came from a further cut that
   a biased score made look free. LGG miRNA is the one untested counter-case,
   on indirect evidence from section 8. Section 7 records three attempts to
   change the synthetic Step 3 behaviour, all negative; section 10 shows the
   behaviour was never universal and section 10.7 shows which direction the
   error ran.
3. **The seed changes which features are selected, as it does for the
   comparators.** Compared at matched panel size across five seeds, the features
   appearing in at least four of five are 12 of 29 on BRCA miRNA, 5 of 14 on GBM,
   3 of 24 on OV and 8 of 70 on BRCA mRNA, where 49 of the 70 were selected by
   exactly one seed. Measured the same way (section 10.2), LASSO and elastic net
   recur at 23% to 58% against SelectOmics's 11% to 41%, and no method anywhere
   exceeds 58%, so this bounds the regime rather than the method. On the
   recurrent fraction SelectOmics leads on BRCA miRNA and trails on OV and BRCA
   mRNA; on the chance-corrected Kuncheva index it leads on 2 of the 4 layers.
   A width-matched null confirms the trailing is real and not an artefact of
   its shorter panels (section 10.2), and also that the one configuration which
   beats every comparator on every correction, held-out ranking on OV at 78%
   recurrent against elastic net's 58%, pays for it with a 110-feature panel.
   Put intervals on those indices, though, and half the comparison dissolves:
   on five seeds the methods are **not distinguishable on BRCA miRNA or GBM
   miRNA** on any metric bar one, while on OV miRNA and BRCA mRNA the
   comparators lead on 0 or 1 of 10 matched seed-pairs at p = 0.002 to 0.021.
   SelectOmics's intervals run three to ten times wider because its panels are
   10 to 100 times shorter, so a league table of point estimates over-reads
   every difference involving a short panel. Separately, the recommendation
   flips between Step 2 and Step 3 on margins as small as 0.0037, which moves
   the delivered panel between 8 and 99 features and is what drags Kuncheva to
   0.264 and 0.244; the overlap coefficient stays at 0.917 and 0.869, so that
   part is a size difference rather than a disagreement. That part is also
   fixed: `enable_holdout_ranking=True` delivers one step on all five seeds on
   all three cohorts and takes OV's Kuncheva from 0.244 to 0.794 (section 10.7).
   It is not a reproducibility fix everywhere, though: on BRCA miRNA, where the
   step never moved in the first place, Kuncheva falls from 0.673 to 0.447
   because the delivered panel grows to two thirds of the layer. What it does
   not fix at all is the feature-level result in section 10.1, which is the one
   that constrains the claims.
4. **A default was wrong, and it was wrong because its evidence was synthetic.**
   `enable_holdout_ranking` was off on the strength of seven datasets where it
   changed three choices for the worse. Five were synthetic, and on them Step 3
   never runs, so that evidence never covered the decision it was later found to
   fix. Where Step 3 does run it gains held-out AUC on all three layers tested,
   0.0078, 0.0241 and 0.0240, and removes the step switching outright. It is still off by default, because every number here was
   measured with it off and because on synthetic data it does harm, but the
   grounds are now stated as a regime rather than a verdict (sections 8 and
   10.7). The same mistake, generalising a synthetic measurement, is recorded
   twice more in this document: the stability claim in section 5.3 and the
   seed-sensitivity claim in section 10.2.

5. **One setting buys much of the reproducibility back, and it is the one
   that changes which samples select.** Five pre-registered attempts, with
   the predictions written before any run (section 10.9). Raising
   `n_consensus_models` from 5 to the package default of 10 lowers three of the
   four set-similarity measures on both miRNA cohorts and separates on none of
   ten comparisons. At 25 the two cohorts split: OV improves on every index,
   recurrent fraction 12.5% to 22.2% and Kuncheva 0.430 to 0.500 with a shorter
   panel and flat AUC, while GBM falls to 19.4% and 0.532. The split is a
   threshold, not a statistical accident, and it is the second defect below.
   Dropping the one seed that trips it leaves GBM mildly negative anyway, -3.8
   points, so the setting is cohort-dependent rather than a general lever.
   Raising
   `quick_tune_iterations` fivefold leaves the panels **bit-identical on 10 of
   10 seeds**, because that budget tunes the models that score a panel and
   never reaches the ones that select it. What moves is the sample set.
   Holding the train/test split fixed raises the recurrent fraction 21.4 and
   20.8 points; selecting on every row raises it 26.8 and 40.4, to 62.5% and
   52.9%, with Kuncheva at 0.844 and 0.809. The second is the only arm of the
   five whose five-seed intervals separate from the baseline's, on 2 of 5
   measures on GBM and 3 of 5 on OV, where every other arm separates on none.
   It is also the only one a user can adopt, since holding one split across
   seeds is not available to a person with one dataset, and it is now the
   `select_on_all_data` setting, which requires `enable_nested_cv` because it
   leaves no held-out set behind. The nested estimate it substitutes is itself
   the steadier number, moving 0.49 and 0.19 times as much across seeds as the
   single held-out AUC it replaces. The costs are a panel 49% and 27% longer
   and about five validated runs instead of one. **It does not win the
   comparison it was meant to answer.** Given the same rows, LASSO and elastic
   net reach 0.997 to 1.000 agreement and 100% recurrence, against
   SelectOmics's 0.844 and 0.809, on panels seven times wider whose
   width-matched chance level is 4% to 6% and so cannot explain it. Both
   comparators fit one convex penalised regression on the whole matrix, which
   has a single optimum, so **all** of their instability in section 10.2 came
   from the split and almost none of SelectOmics's does. Equalising the
   protocol therefore widens the gap: where the split-based comparison found
   the three methods indistinguishable on GBM miRNA, the all-rows comparison
   does not. The setting is still the right default, because it improves the
   panel at no cost to accuracy, but the reproducibility criticism in section
   10 stands and is sharper than before.
   **Nor does averaging rescue it once the rows are fixed.** The claim that
   the churn is in the samples rather than the models was registered as a
   prediction and tested on top of this arm: 10 and 25 consensus models on
   every row, both cohorts, five seeds. The Kuncheva index was predicted to
   rise in all four cells and rises in one, 0.844 to 0.868 on GBM at 25 models,
   separating in none, while OV falls at both settings. The best of the six
   cells is 0.868 against the comparators' 0.99 and above. So "more models does
   nothing" is a property of the package and not an artefact of the split
   moving underneath it, and `n_consensus_models` is not a lever at either
   setting of `select_on_all_data`.
   Two incidental defects surfaced on the way, both recorded in section
   10.9: each step reports the **best** of its `n_consensus_models` CV AUCs
   rather than their average, which inflates the per-step figure by a measured
   0.0137 and 0.0100 AUC at the default 5 models and 0.0199 and 0.0164 at 25,
   and the generalisation gap derived from it by the same amount, while leaving
   the step choice and the held-out AUC untouched; and because Step 3 skips
   below 30 features, a
   Step 2 output of 29 is passed through whole, so on one seed a stricter
   Step 2 delivered 29 features where the looser setting delivered 7.

---

## 12. Reproducing

```bash
# from package/benchmarks/
python benchmark_synthetic.py --full --seeds 5 --workers 8 -o results_full_5seed
python benchmark_lgg.py --layers mRNA Methy miRNA CNV merged --folds 5 --repeats 2 --workers 6
python role_comparison.py --workers 6
python nested_recommendation.py --dataset gbm_mirna   # one per dataset, then:
python nested_recommendation.py --report
python holdout_ranking_check.py --dataset gbm_mirna   # one per dataset, then:
python holdout_ranking_check.py --report
```

Both harnesses checkpoint per trial and resume: re-running skips work already
recorded, so an interrupted run costs at most one trial. A failing trial is
logged and skipped rather than ending the run; pass `on_error="raise"` to
`run_tasks` if you would rather it stop.

Raw outputs: `results_full_5seed/benchmark_raw.csv` (615 rows),
`results_lgg/benchmark_lgg_10fold.csv` (400 rows),
`results_role_comparison.csv` (220 rows).
