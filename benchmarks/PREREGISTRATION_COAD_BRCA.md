# Pre-registration: extending the real-data benchmark to COAD and BRCA

**Written 2026-09-25, before any COAD or BRCA file was downloaded and before
any result on either cohort was computed or inspected.**

This document exists because the LGG result is already known. Choosing which
cohorts to add, or which layers to report, after seeing how they turn out is
the ordinary way a benchmark quietly stops being evidence. Everything that
could be decided in advance is decided here, and any departure from it is
logged in the deviations section at the end, with its date and reason.

---

## 1. Why extend at all

Section 5 of `BENCHMARKS.md` rests on a single cohort. Both of its real-data
headlines are therefore n = 1:

- **Parsimony transfers.** On the merged LGG matrix SelectOmics returned 18
  features from 34 021 at AUC 0.9885, where the best of eight methods reached
  0.9891 using 11 199 features.
- **Stability does not transfer.** SelectOmics led stability on synthetic data
  (Kuncheva 0.690 against 0.420 next-best) and was beaten by ElasticNet and
  LASSO on all five LGG layers.

One cohort cannot distinguish a property of the method from a property of
lower-grade glioma. Neither claim should stand on it alone.

## 2. What is available, and what is excluded

MLOmics at the pinned revision `4bfee25b63781c5cce1acaf64f8cbf3d51f02b12`
carries **five labelled classification cohorts**: BRCA, COAD, GBM, LGG and OV.
Three are already used here (LGG in the benchmark, GBM and OV in the examples).
**COAD and BRCA are the only two that remain.**

The nine further cohorts on the MLOmics site (ACC, KIRC, KIRP, LIHC, LUAD,
LUSC, PRAD, THCA, THYM) are the clustering datasets. They ship no subtype
labels, only survival tables. Deriving labels from survival would change the
task, the metric and the meaning of every comparison on this page, so they are
excluded. This exclusion is declared now so that it cannot later look like a
cohort was dropped for its result.

**Both remaining cohorts are registered here.** COAD runs first because it is
affordable. BRCA runs under the decision rule in section 5. If BRCA is not run,
this document records that it was planned, and why it was not.

## 3. Protocol

Identical to the LGG run in every respect that could be held identical. No
parameter is tuned to either cohort, and SelectOmics runs at the same defaults
as every comparator.

| Item | Value |
|---|---|
| Harness | `benchmark_lgg.py`, unchanged except for the input path |
| Data | MLOmics `Aligned` variant, revision `4bfee25b...`, SHA-256 checked |
| Layers | miRNA, mRNA, Methy, CNV, merged |
| Methods | SelectOmics, LASSO, ElasticNet, RFECV, SHAP, RF importance, permutation importance, variance-plus-correlation baseline |
| Folds | 5-fold cross-validation, 2 repeats, so 10 folds |
| Seed | 0 |
| Trials | 5 layers x 8 methods x 10 folds = 400 per cohort |
| Tuning | none, all methods at library defaults |

Axes, as in section 5 of `BENCHMARKS.md`: held-out macro one-versus-rest AUC,
Kuncheva stability across the 10 folds, and panel size. There is no ground
truth on real data, so F1 against a true feature set is unavailable.

The sample count of each cohort is **not yet known**, since no file has been
downloaded. Nothing in this protocol depends on it, except the fold reduction
in section 5.

## 4. Predictions

Each is falsifiable, and each names what counts as a failure. They are written
so that a reader can check them against the result table without interpretation.

**P1. Parsimony holds.** On the merged matrix of each cohort, SelectOmics
returns the shortest panel of any method that achieves AUC >= 0.6.
*Fails if* any method with AUC >= 0.6 returns a shorter panel.
The AUC condition is what excludes the degenerate case: on LGG, permutation
importance returned a single feature at AUC 0.746 and 0.806, which is shorter
and useless. The threshold is set at 0.6 now, in advance, and not adjusted.

**P2. Parsimony stays cheap.** On the merged matrix of each cohort,
SelectOmics's AUC is within 0.01 of the best method's.
*Fails if* the gap exceeds 0.01. On LGG the gap was 0.0006.

**P3. The stability caveat replicates.** On each cohort, ElasticNet and LASSO
each exceed SelectOmics's Kuncheva stability on at least three of the five
layers.
*Fails if* SelectOmics matches or leads either comparator on three or more
layers, which would mean the LGG stability finding does not generalise and the
caveat in `BENCHMARKS.md` and the preprint is too strong.

**P4. The advantage erodes with sample size.** BRCA carries roughly five times
LGG's samples, judged from file sizes before download. The package claims its
advantage grows with p and shrinks when n is large, a claim currently supported
only by synthetic adversarial scenarios. We therefore predict **in advance that
BRCA is the weaker case for SelectOmics**: specifically that its merged-matrix
AUC gap to the best method is larger on BRCA than on LGG's 0.0006.
*Fails if* the BRCA gap is smaller than the LGG gap.

P4 is a prediction of our own method's relative weakness. It is recorded before
the run for the same reason the synthetic suite includes adversarial scenarios:
a benchmark that only ever predicts its own wins is not measuring anything.

### P5, added 2026-09-27, before any BRCA trial had produced a panel

Added while the BRCA run was in progress. At the time of writing it had
completed 3 of 400 trials, all of them comparator methods on the merged layer,
and **no SelectOmics panel on BRCA had been produced or inspected**. It is
added because BRCA is the only cohort in MLOmics where clinical relevance can
be tested directly, and declaring the test after seeing the panel would be
worthless.

**Why BRCA and not the others.** Its labels are the PAM50 intrinsic subtypes,
which are themselves defined by a gene expression signature, so the biology
that generated the labels is known and nameable. Its feature space contains
ESR1, PGR, ERBB2, MKI67, FOXA1, GATA3, MYBL2 and BIRC5, and unlike GBM, OV and
LGG it carries **no placeholder-named features** (section 9). The other
cohorts cannot support this test: LGG subtyping turns on IDH mutation and
1p/19q codeletion, and MLOmics carries no mutation layer at all.

**P5. The BRCA panel contains recognisable breast-cancer biology.** At least
one of ESR1, PGR, ERBB2, FOXA1, GATA3, MKI67, MYBL2 or BIRC5 appears in the
SelectOmics merged panel in **at least 5 of the 10 folds**.
*Fails if* none of the eight reaches 5 folds.

The same counts are reported for every comparator method, whatever P5 shows.
On COAD, SelectOmics recovered MLH1 in 5 of 10 folds while five comparators
recovered it in 10 of 10, so a bare "it found a known gene" claim is not
evidence of an advantage and will not be presented as one.

## 5. Decision rule for BRCA

BRCA runs **regardless of what COAD shows**. The only open question is the
protocol, because cost scales with sample size and the merged layer already
costs about 6 828 seconds per fold on LGG:

- If a single BRCA merged fold completes in **under 4 hours**, run the full
  protocol above.
- If it takes **4 hours or more**, run 5 folds (1 repeat) rather than 10, on
  all five layers, and record the reduction here.
- If a single fold exceeds **12 hours**, run the merged and mRNA layers only,
  at 5 folds, and record that.

The reduction is by runtime alone. It is never by result.

## 6. Reporting commitment

- **Both cohorts are reported**, whichever way each prediction falls, in
  `BENCHMARKS.md` section 5 and in the preprint.
- **No layer, fold or method is dropped** after the fact. A trial that fails
  technically is reported as a failure with its error, not silently omitted.
- **Failed predictions are reported as failures**, in the same place and with
  the same prominence as successes. If P1 or P2 fails on either cohort, the
  claim that parsimony transfers to real data is weakened in the text of both
  documents, not footnoted.
- **The existing LGG numbers are not re-run or revised** as part of this. They
  stand as published.
- Raw per-trial output is committed alongside the existing results, as
  `results_coad/` and `results_brca/`.

## 7. What each outcome would mean

| Outcome | Consequence for the claims |
|---|---|
| P1, P2, P3 hold on both | The real-data claims generalise across three cohorts. The stability caveat stands as written. |
| P1 or P2 fails on COAD | Parsimony is a property of LGG rather than of the method. Both documents are rewritten to say so. |
| P1 or P2 fails on BRCA only | Consistent with P4 and with the package's stated regime: the advantage is a small-n property. The regime statement becomes a measured result on real data rather than a synthetic one. |
| P3 fails | The stability caveat is softened, and the synthetic-to-real gap becomes cohort-specific rather than general. |
| P4 fails | The claim that the advantage erodes with n is not supported on real data, and the discussion says so. |

## 8. Deviations

**None to the protocol, the predictions or the reporting commitment.** Any
later change is recorded here with its date and reason.

### Correction to a premise, 2026-09-27

P4 says BRCA "carries roughly five times LGG's samples, judged from file sizes
before download". **That estimate was wrong.** BRCA holds **671 samples against
LGG's 247, a ratio of 2.7**, not 5. The file sizes are larger per sample than
LGG's for reasons of numeric formatting rather than sample count.

The prediction itself is unchanged, because it was stated on the AUC gap and
not on the ratio: P4 still fails if BRCA's merged gap is smaller than LGG's
0.0006. It is recorded here because the reasoning behind the prediction was
weaker than it appeared, and 2.7 times the samples is a milder test of the
large-n claim than 5 times would have been.

BRCA's classes are 353 / 42 / 132 / 31 / 113 across five subtypes. The smallest
holds 31 samples, so unlike COAD every fold can contain every class and no
undefined AUC folds are expected.

### Layer order, 2026-09-27

BRCA runs the merged layer first rather than last. The protocol in section 3
does not fix layer order, and running merged first is what allows the runtime
rule in section 5 to be applied after the first merged fold rather than at the
end of the run. No other aspect of the protocol changes.

### Observations recorded before the COAD run, which changed nothing

2026-09-25, after downloading COAD and reading its labels, before any trial ran.

COAD is **260 samples, 4 classes, at 174 / 48 / 34 / 4**. The smallest class
holds **four samples**, so 5-fold stratified cross-validation cannot place a
member of it in every fold: some folds will contain none, and the macro
one-versus-rest AUC for that class will be unreliable or undefined there.

**The protocol is not changed for this.** Reducing to 4 folds, merging classes
or dropping the small class would each break comparability with the LGG run,
which is the entire point of the exercise, and each would be a choice made
after looking at the data. Every method faces the identical folds, so the
comparison between methods stays fair even where the class-3 scores are noise.

What this does change is how the COAD result may be read, so it is recorded
now rather than offered afterwards as an explanation: **COAD is a harder and
noisier cohort than LGG**, and a failure of P1, P2 or P3 on it must be reported
as a failure, not attributed to the class imbalance unless the per-class
evidence actually supports that.

---

## 9. A data finding: features that cannot be named

Found on 2026-09-27 while reading the delivered panels, and recorded here
because it constrains what any of this evidence can say about clinical use.

**Three of the five cohorts carry features with placeholder names** of the form
`ZZZ<number>` and `ZZEF<number>`, in the mRNA layer upstream:

| Cohort | placeholder mRNA features | share |
|---|---:|---:|
| LGG | 1 411 of 11 343 | 12.4 % |
| OV | 1 386 of 11 343 | 12.2 % |
| GBM | 1 339 of 11 343 | 11.8 % |
| COAD | 0 | 0 % |
| BRCA | 0 | 0 % |

Counted with the rule now implemented in `mlomics_data.is_confirmed_gene`,
which matches `ZZZ<n>` and `ZZEF<n>` while exempting **ZZZ3 and ZZEF1, which
are real genes**. An earlier count here required two or more digits and so
missed single-digit placeholders such as ZZEF2 and ZZZ4; the figures above
supersede it.

Across the full merged LGG matrix the rate is **14.4 %**, 4 908 of 34 021,
spread over mRNA (1 411), methylation (2 667) and copy number (830). The miRNA
layer is unaffected in every cohort. GBM loses 4 832 and OV 4 855 on the same
count.

**They are real measurements, not junk.** Their association with the class
label is lower than named features but far from absent: mean eta-squared 0.060
against 0.094, and they make up 11.4 % of the thousand most class-associated
features against a 14.4 % base rate. Several reach eta-squared above 0.89. So
no published statistic on these cohorts is contaminated by noise columns, and
nothing already reported needs revision on this account.

**What it does affect is clinical readability.** A feature that cannot be
mapped to a gene cannot be mapped to an assay. The delivered GBM and OV example
panels each contain two such features, 8 % and 13 % of the panel. Any claim
about biological or clinical relevance drawn from GBM, OV or LGG carries that
qualification; claims drawn from COAD and BRCA do not.

**Separately, some canonical genes are absent from the feature space
altogether**, including EGFR, PDGFRA, TP53 and APC, and ERBB2 appears only in
the methylation and copy-number layers. No method can select what is not
there, and an absence of canonical markers in a panel must be checked against
the feature space before it is read as a failure of the selector.

### Are they fabricated? Tested 2026-09-27

Tested because a benchmark should not contain synthetic features presented as
measurements, and because if they were fabricated they had to be removed.

On LGG mRNA, the non-constant placeholder features are statistically
indistinguishable from named genes: median maximum absolute correlation with
2 000 named genes **0.667 against 0.683**, with 94.5 % correlating above 0.5
against 91.5 % for named features, and the same distribution shape (median
absolute skew 0.31 against 0.35, median kurtosis 0.48 against 0.63, all 247
values distinct). Fabricated columns cannot sit inside co-expression structure
like that; noise at n = 247 would peak near 0.2 to 0.3.

**They are real measurements with lost identifiers, not padding.** What is
unconfirmed is the gene, not the data.

Of the 1 411 placeholder mRNA features, **778 are entirely zero**, against 28 %
of named features. Absent genes were encoded as literal zeros rather than as
missing values, which conflates a measurement with an absence. Step 1a drops
constant columns before selection, so nothing already published is affected.
**Of the 7 773 LGG mRNA features that actually reach selection, 633, or 8.1 %,
are unnamed.**

### Declared sensitivity analysis, 2026-09-27, launched before its result existed

**Question.** If features whose gene identity cannot be confirmed are excluded
before selection, does any conclusion of the LGG benchmark change?

**Design.** LGG mRNA only, the layer where the issue concentrates. 4 892
placeholder features are dropped from the merged matrix, leaving 29 130
columns and 9 941 mRNA features. This run used the earlier two-or-more-digits
rule, so 16 single-digit placeholders survived it, 9 of them in mRNA out of
9 941. The conclusion below does not turn on those nine. The protocol is otherwise identical to the
published run, including seed 0, 5 folds and 2 repeats, so the folds are the
same rows and the comparison is paired. All eight methods run.

**What would change our minds.** A full rerun of every MLOmics result is
justified if, on this layer, removing unconfirmed features changes the ordering
of methods on panel size or stability, or moves any method's AUC by more than
0.01. If the ordering holds and AUC moves by less than that, the finding is
reported as a limitation and the published numbers stand.

**Reported either way**, including if the filtered result flatters SelectOmics
less than the published one.

#### Result, 2026-09-27

| Method | n published | n filtered | AUC published | AUC filtered | dAUC | stability published | stability filtered |
|---|---:|---:|---:|---:|---:|---:|---:|
| SelectOmics | 17.6 | 18.1 | 0.9866 | 0.9877 | +0.0011 | 0.552 | 0.557 |
| SHAP | 108.4 | 106.1 | 0.9876 | 0.9878 | +0.0002 | 0.268 | 0.265 |
| RFECV | 113.0 | 99.0 | 0.9876 | 0.9875 | -0.0001 | 0.265 | 0.276 |
| RF importance | 894.4 | 875.6 | 0.9872 | 0.9871 | -0.0001 | 0.168 | 0.176 |
| LASSO | 408.4 | 377.6 | 0.9881 | 0.9878 | -0.0003 | 0.646 | 0.648 |
| ElasticNet | 718.3 | 661.1 | 0.9874 | 0.9871 | -0.0004 | 0.640 | 0.640 |
| Variance + correlation | 5525.4 | 4840.9 | 0.9885 | 0.9890 | +0.0005 | 0.714 | 0.684 |
| Permutation importance | 6806.2 | 5965.0 | 0.8942 | 0.8949 | +0.0007 | -0.700 | -0.700 |

**AUC: comfortably within tolerance.** The largest move of any method is
**0.0011**, against a threshold of 0.01.

**Ordering: the rule was triggered, and the rule was badly drawn.** On both
panel size and stability, **SHAP and RFECV swap adjacent places** and nothing
else moves. On panel size they go from 108.4 and 113.0 to 106.1 and 99.0; on
stability from 0.268 and 0.265 to 0.265 and 0.276. SelectOmics holds first
place on panel size by a factor of five and fifth place on stability in both
arms.

By the letter of the rule a full rerun is justified. **The rule should have
distinguished an ordering that carries a conclusion from two mid-table
comparators trading places within noise.** No statement in `BENCHMARKS.md` or
the preprint depends on whether SHAP or RFECV returns the third-shortest
panel. This is recorded rather than quietly reinterpreted, and the decision on
whether to rerun everything rests with the author, not with this document.

**The finding that matters is that the filtering is free.** Excluding every
unconfirmed feature leaves SelectOmics with the same panel size (17.6 to 18.1),
the same stability (0.552 to 0.557) and marginally better AUC (0.9866 to
0.9877). So excluding features whose gene identity cannot be confirmed can be
adopted as policy on scientific grounds at no measurable cost, independently of
whether the already-published numbers are regenerated.

## 10. Outcome

Both cohorts completed, 400 trials each. Reported in `BENCHMARKS.md` sections
5.5 and 5.6; raw per-fold output in `results_coad/` and `results_brca/`.

| Prediction | Verdict | Evidence |
|---|---|---|
| P1, parsimony holds | **HOLDS** | 19 features against 1,391 on COAD merged, 20 against 4,054 on BRCA merged |
| P2, within 0.01 AUC on merged | **FAILS on both** | COAD 0.0104, BRCA 0.0166 |
| P3, stability caveat replicates | **HOLDS** | ElasticNet or LASSO leads Kuncheva on 9 of 10 cohort-layer combinations |
| P4, advantage erodes with n | **HOLDS** | BRCA at n=671 concedes 0.0166 against LGG's 0.0006 at n=247 |
| P5, recognisable BRCA biology | **HOLDS** | FOXA1 in 10 of 10 folds, ESR1 in 9 of 10, against a threshold of at least one marker in 5 of 10 |

**P2 failed and is reported as failed.** Both margins are small, 0.0104 and
0.0166 against a threshold of 0.01, but a threshold declared in advance is not
renegotiated afterwards. The finding is that parsimony is not free on these two
cohorts, unlike on LGG where the merged-matrix gap was 0.0006.

**What P5 does not say.** The prediction asked only for at least one marker, and
the panel contains two, FOXA1 and ESR1. It does not contain ERBB2, GATA3, MYBL2
or BIRC5 in any meaningful number of folds, while ElasticNet finds 7.3 of the 8
using about 7,000 features. The defensible claim is enrichment, 10.3 markers per
100 features selected against 0.61 for the next best method, not coverage.

**Two observations recorded for anyone reusing this benchmark.**

1. `PermImportance` is degenerate on BRCA: it selects 1 feature in six folds and
   the entire layer in the other four. Its averaged summary row describes
   neither behaviour.
2. Per-fold panel sizes vary enough that a mean of per-fold ratios is
   misleading. The enrichment figures above are pooled, total markers over total
   features selected, which is why they differ from a naive per-fold average.
