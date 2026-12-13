"""Does SelectOmics recur less than LASSO and elastic net, or does it just
return shorter panels?

Recurrent fraction, Jaccard and overlap coefficient all rise with panel length,
so comparing a 16-feature panel with a 113-feature one measures the width
difference. Two ways to remove it:

  1. A width-matched NULL. If a method draws k of p features at random on each
     of 5 seeds, some features recur by chance alone. Treating each feature's
     appearance as independent with probability q = k/p:

         P(a feature appears in at least 4 of 5) = 5 q^4 (1-q) + q^5
         E[union]                                = p (1 - (1-q)^5)
         expected recurrent fraction             = P(>=4 of 5) / (1 - (1-q)^5)

     The excess over that null is what the method contributes beyond its width.
     A Monte Carlo check is run alongside, because the independence assumption
     is an approximation when panel size is fixed rather than binomial.

  2. Compare at matched width directly, using the held-out ranking arm, whose
     panels are 93 to 192 features against the comparators' 74 to 125.

Run from package/benchmarks.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from seed_stability import _agreement          # noqa: E402

OUT = Path("results_seed_stability")
POOL = {"brca_mirna": 286, "gbm_mirna": 286, "ov_mirna": 286, "brca_mrna": 11343}
RNG = np.random.default_rng(0)
N_MC = 4000


def files(d):
    return sorted(d.glob("result_*.json"), key=lambda p: int(p.stem.split("_")[1]))


def so(tier, arm, key):
    return [set(json.loads(f.read_text(encoding="utf-8"))[key])
            for f in files(OUT / f"{tier}_{arm}")]


def cp(tier, m):
    return [set(json.loads(f.read_text(encoding="utf-8"))["panels"][m])
            for f in files(OUT / "comparators" / tier)]


def null_analytic(sizes, p):
    """Expected recurrent fraction for random panels of these sizes."""
    q = float(np.mean(sizes)) / p
    p_rec = 5 * q ** 4 * (1 - q) + q ** 5
    p_seen = 1 - (1 - q) ** 5
    return p_rec / p_seen if p_seen > 0 else float("nan")


def null_mc(sizes, p, n=N_MC):
    """Same thing by simulation, drawing each panel at its true size."""
    out = np.empty(n)
    for i in range(n):
        panels = [set(RNG.choice(p, size=k, replace=False)) for k in sizes]
        freq = {}
        for s in panels:
            for f in s:
                freq[f] = freq.get(f, 0) + 1
        union = len(freq)
        rec = sum(1 for v in freq.values() if v >= 4)
        out[i] = rec / union if union else float("nan")
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


ARMS = [
    ("SelectOmics, default (last step)", lambda t: so(t, "armA", "last_step_panel")),
    ("SelectOmics, held-out ranking", lambda t: so(t, "armA_holdout", "panel")),
    ("LASSO", lambda t: cp(t, "LASSO")),
    ("ElasticNet", lambda t: cp(t, "ElasticNet")),
]

print("=" * 104)
print("OBSERVED RECURRENCE vs A WIDTH-MATCHED NULL")
print("=" * 104)
print(f"{'layer':11s} {'method':34s} {'sizes':>11s} {'obs':>6s} "
      f"{'null':>6s} {'MC null [95%]':>18s} {'excess':>8s} {'Kuncheva':>9s}")

results = {}
for tier, pool in POOL.items():
    for label, get in ARMS:
        d = OUT / (f"{tier}_armA_holdout" if "held-out" in label else "")
        if "held-out" in label and not (OUT / f"{tier}_armA_holdout").exists():
            continue
        panels = get(tier)
        a = _agreement(panels, pool)
        sizes = a["panel_sizes"]
        obs = 100 * a["recurrent_set_size"] / a["union_size"]
        nul = 100 * null_analytic(sizes, pool)
        mc, lo, hi = null_mc(sizes, pool)
        mc, lo, hi = 100 * mc, 100 * lo, 100 * hi
        results[(tier, label)] = dict(obs=obs, null=nul, mc=mc, lo=lo, hi=hi,
                                      excess=obs - mc, kun=a["kuncheva_across_seeds"],
                                      sizes=(min(sizes), max(sizes)),
                                      width=100 * float(np.mean(sizes)) / pool)
        print(f"{tier:11s} {label:34s} {str(min(sizes))+'-'+str(max(sizes)):>11s} "
              f"{obs:5.0f}% {nul:5.0f}% {mc:7.1f}% [{lo:4.1f},{hi:5.1f}] "
              f"{obs - mc:+7.1f} {a['kuncheva_across_seeds']:9.3f}")

print()
print("=" * 104)
print("THE CLAIM UNDER TEST: 'SelectOmics is less reproducible than LASSO and")
print("elastic net.'  Excess over each method's own width-matched null:")
print("=" * 104)
for tier in POOL:
    print(f"\n{tier}")
    rows = [(lab, results[(tier, lab)]) for lab, _ in ARMS
            if (tier, lab) in results]
    rows.sort(key=lambda r: -r[1]["excess"])
    for lab, r in rows:
        print(f"   {r['excess']:+6.1f} points over null   "
              f"(obs {r['obs']:.0f}%, null {r['mc']:.1f}%, "
              f"width {r['width']:.0f}% of layer)   {lab}")
    best = rows[0][0]
    so_def = results[(tier, "SelectOmics, default (last step)")]["excess"]
    comp = max(results[(tier, m)]["excess"] for m in ("LASSO", "ElasticNet"))
    print(f"   -> best: {best}")
    print(f"   -> SelectOmics default {so_def:+.1f} vs best comparator {comp:+.1f}: "
          f"{'SelectOmics' if so_def > comp else 'comparator'}")
    if (tier, "SelectOmics, held-out ranking") in results:
        soh = results[(tier, "SelectOmics, held-out ranking")]["excess"]
        print(f"   -> SelectOmics held-out {soh:+.1f} vs best comparator {comp:+.1f}: "
              f"{'SelectOmics' if soh > comp else 'comparator'}")

print()
print("=" * 104)
print("TALLY")
print("=" * 104)
for arm in ("SelectOmics, default (last step)", "SelectOmics, held-out ranking"):
    wins = layers = 0
    for tier in POOL:
        if (tier, arm) not in results:
            continue
        layers += 1
        comp = max(results[(tier, m)]["excess"] for m in ("LASSO", "ElasticNet"))
        wins += results[(tier, arm)]["excess"] > comp
    print(f"  {arm}: beats both comparators on {wins} of {layers} layers "
          f"(excess over width-matched null)")
