"""
Does the reproducibility comparison survive its own uncertainty?

Section 10.2 compares stability indices between methods and names winners. Every
one of those numbers rests on FIVE seeds and was reported without an interval,
which is the same fault the rest of this package just fixed for held-out
metrics. This script puts an interval on each one and asks whether the
differences are distinguishable at all.

Method. The estimand is an aggregate over the five panels (Kuncheva, the
recurrent fraction, mean pairwise Jaccard, mean overlap), so there is no
per-seed value to average and the usual standard error does not apply. Two
tools, both appropriate to n = 5:

  * **Delete-one jackknife over seeds.** Recompute the index on each of the
    five leave-one-seed-out subsets, then
    SE_jack = sqrt((n-1)/n * sum((theta_i - theta_bar)^2)), and
    theta +/- 1.96 * SE_jack. `_agreement` defines the recurrent set as "in at
    least k-1 of k panels", so it adapts when k drops from 5 to 4.
  * **Paired per-pair differences.** The comparator runs used the same splits
    as SelectOmics for a given seed, so the ten seed-pairs are matched. For
    each pair, Jaccard for SelectOmics minus Jaccard for the comparator, then
    an exact sign test. The pairs share seeds and are therefore dependent, so
    this is a descriptive check on direction, not an independent p-value.

Resampling seeds with replacement is deliberately NOT used: a duplicated seed
is its own panel, scores agreement 1.0 against itself and inflates every index.

Run from package/benchmarks.
"""
import json
import sys
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from seed_stability import _agreement, jaccard          # noqa: E402

OUT = Path("results_seed_stability")
POOL = {"brca_mirna": 286, "gbm_mirna": 286, "ov_mirna": 286, "brca_mrna": 11343}
Z = 1.959963984540054

METRICS = {
    "Kuncheva":          lambda a: a["kuncheva_across_seeds"],
    "recurrent %":       lambda a: 100.0 * a["recurrent_set_size"] / a["union_size"],
    "mean Jaccard":      lambda a: a["mean_pairwise_jaccard"],
    "mean overlap":      lambda a: a["mean_overlap_coefficient"],
    "trustworthy % of panel": lambda a: (100.0 * a["recurrent_set_size"]
                                         / a["panel_size_mean"]),
}


def files(d):
    return sorted(d.glob("result_*.json"), key=lambda p: int(p.stem.split("_")[1]))


def panels(tier, method):
    """The five panels, in seed order, for one method on one layer."""
    if method == "SelectOmics":
        return [set(json.loads(f.read_text(encoding="utf-8"))["last_step_panel"])
                for f in files(OUT / f"{tier}_armA")]
    if method == "SelectOmics (held-out)":
        d = OUT / f"{tier}_armA_holdout"
        if not d.exists():
            return None
        return [set(json.loads(f.read_text(encoding="utf-8"))["panel"])
                for f in files(d)]
    return [set(json.loads(f.read_text(encoding="utf-8"))["panels"][method])
            for f in files(OUT / "comparators" / tier)]


def jackknife(ps, pool, fn):
    """Point estimate and 95% jackknife interval for one index."""
    full = fn(_agreement(ps, pool))
    if full is None:
        return None, None, None, None
    n = len(ps)
    loo = []
    for i in range(n):
        sub = [p for j, p in enumerate(ps) if j != i]
        v = fn(_agreement(sub, pool))
        if v is not None:
            loo.append(float(v))
    if len(loo) < 2:
        return float(full), None, None, None
    bar = float(np.mean(loo))
    se = sqrt((n - 1) / n * float(np.sum((np.array(loo) - bar) ** 2)))
    return float(full), float(full) - Z * se, float(full) + Z * se, se


def sign_test(diffs):
    """Two-sided exact sign test, ties dropped."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 0, 0, 1.0
    k = min(pos, neg)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return pos, neg, min(1.0, p)


def fmt(v, lo, hi, digits=3):
    if v is None:
        return "n/a"
    if lo is None:
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


COMPARATORS = ("LASSO", "ElasticNet")
ARMS = ("SelectOmics", "SelectOmics (held-out)") + COMPARATORS

print("#" * 100)
print("STABILITY INDICES WITH 95% JACKKNIFE INTERVALS OVER SEEDS (n = 5)")
print("#" * 100)

overlap_tally = {m: {"sep": 0, "tot": 0} for m in METRICS}

for tier, pool in POOL.items():
    print(f"\n{'=' * 100}\n{tier}   (pool {pool} features)\n{'=' * 100}")
    data = {a: panels(tier, a) for a in ARMS}
    for mname, fn in METRICS.items():
        print(f"\n  {mname}")
        est = {}
        for a in ARMS:
            if data[a] is None:
                continue
            v, lo, hi, se = jackknife(data[a], pool, fn)
            est[a] = (v, lo, hi)
            sizes = [len(x) for x in data[a]]
            print(f"    {a:24s} {fmt(v, lo, hi):>28s}   "
                  f"(panels {min(sizes)} to {max(sizes)})")
        # Is SelectOmics distinguishable from the best comparator?
        best = max(COMPARATORS, key=lambda c: est[c][0] if c in est else -9e9)
        if "SelectOmics" in est and best in est:
            s, slo, shi = est["SelectOmics"]
            c, clo, chi = est[best]
            overlap_tally[mname]["tot"] += 1
            if None in (slo, clo):
                verdict = "no interval"
            elif shi < clo or chi < slo:
                verdict = f"SEPARATED ({'SelectOmics' if s > c else best} ahead)"
                overlap_tally[mname]["sep"] += 1
            else:
                verdict = "intervals OVERLAP, not distinguishable"
            print(f"    -> default vs {best}: {verdict}")

print()
print("#" * 100)
print("HOW OFTEN IS THE DIFFERENCE EVEN RESOLVABLE?")
print("#" * 100)
for mname, d in overlap_tally.items():
    print(f"  {mname:24s} separated on {d['sep']} of {d['tot']} layers")

print()
print("#" * 100)
print("PAIRED PER-PAIR JACCARD, ten matched seed-pairs per layer")
print("  (same splits for both methods at a given seed; pairs share seeds and")
print("   are therefore dependent, so read direction not significance)")
print("#" * 100)
for tier, pool in POOL.items():
    ps_so = panels(tier, "SelectOmics")
    print(f"\n{tier}")
    for comp in COMPARATORS:
        ps_c = panels(tier, comp)
        diffs = [jaccard(ps_so[i], ps_so[j]) - jaccard(ps_c[i], ps_c[j])
                 for i, j in combinations(range(5), 2)]
        pos, neg, p = sign_test(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"  vs {comp:11s} mean diff {np.mean(diffs):+.3f}  "
              f"spread [{lo:+.3f}, {hi:+.3f}]  "
              f"SelectOmics higher on {pos}/{pos + neg} pairs  sign p = {p:.3f}")
