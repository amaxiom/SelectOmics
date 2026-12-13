"""
Did more averaging buy reproducibility, and what did it cost?

Reads the arms declared in PREREGISTRATION_VARIANCE_REDUCTION.md and scores
each against the four predictions written before any of them ran. Written
before the first arm finished, for the same reason the predictions were:
a comparison defined after seeing the numbers is not a test of anything.

Arms, per cohort:

  {tier}_armA       the published baseline, n_consensus_models = 5
  {tier}_armA_m10   the package default, 10
  {tier}_armA_m25   past the default, 25
  {tier}_armA_t50   quick_tune_iterations 10 to 50
  {tier}_armB       one train/test split installed into every seed
  {tier}_armC       selection on every row, nothing held out

Every index is reported with a delete-one interval over the five seeds, the
same construction section 10.2 uses, because the point estimates in this
comparison are not separable without one and the whole purpose is to detect a
change. Seeds are never resampled with replacement: a duplicated seed scores
agreement 1.000 against itself and inflates every index.

All panels are read from `last_step_panel`, never `panel`. Arm B runs no
validation stage, so it has no recommendation and its `panel` is already the
last completed step; taking the last step everywhere is what makes the arms
comparable. The same choice is why section 10's published figures use it.

Two numbers are deliberately not compared across arms. The per-step AUC each
step reports is the best of its n_consensus_models pipelines, so it rises with
n on its own; see the confound recorded in the pre-registration. Held-out test
AUC is scored once on rows no model saw and is safe, so that is what V2 reads.

Run from package/benchmarks.
"""
import json
import sys
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_stability import _agreement                        # noqa: E402

OUT = Path(__file__).resolve().parent / "results_seed_stability"
POOL = {"gbm_mirna": 286, "ov_mirna": 286}
NESTED = Path(__file__).resolve().parent / "results_nested_seeds"
Z = 1.959963984540054
N_SEEDS = 5                     # the protocol's seed count; arms short of it are not compared
RECURRENT_CEILING = 60.0        # V3: the level no method has beaten on real data
AUC_TOLERANCE = 0.01            # V2: how much held-out AUC may fall
V6_MIN_GAIN = 20.0              # V6: the baseline gain Arm C must match
V5_BAND = 10.0                  # V5: how far Arm C may sit from Arm B
V5_CEILING = 0.95               # V5: the Kuncheva level Arm C stays under
V11_COMPARATOR = 0.99           # V11: the level LASSO and elastic net reach

ARMS = [
    ("armA",     "baseline, 5 models"),
    ("armA_m10", "10 models"),
    ("armA_m25", "25 models"),
    ("armA_t50", "50 tuning iters"),
    ("armB",     "split held fixed"),
    ("armC",     "all rows select"),
    ("armC_m10", "all rows, 10 models"),
    ("armC_m25", "all rows, 25 models"),
]

METRICS = {
    "Kuncheva":        lambda a: a["kuncheva_across_seeds"],
    "recurrent %":     lambda a: 100.0 * a["recurrent_set_size"] / a["union_size"],
    "mean Jaccard":    lambda a: a["mean_pairwise_jaccard"],
    "mean overlap":    lambda a: a["mean_overlap_coefficient"],
    "trustworthy %":   lambda a: 100.0 * a["recurrent_set_size"] / a["panel_size_mean"],
}


def load(tier, arm, seeds=None):
    """Panels in seed order, plus the per-seed scalars, or None if absent.

    ``seeds`` restricts the read to a given set, which is what keeps a
    half-finished arm from being compared against a finished one. The
    recurrent set is defined as "in at least k-1 of k panels", so it is
    2 of 3 on a partial arm against 4 of 5 on a complete one: a far weaker
    bar that inflates the partial arm by tens of points for no reason but
    its seed count. Measured here mid-run: GBM at three seeds read 66.7%
    recurrent against the finished baseline's 35.7%, almost all of it that
    artefact.
    """
    d = OUT / f"{tier}_{arm}"
    if not d.is_dir():
        return None
    files = sorted(d.glob("result_*.json"),
                   key=lambda p: int(p.stem.split("_")[1]))
    if seeds is not None:
        files = [f for f in files if int(f.stem.split("_")[1]) in seeds]
    if len(files) < 2:
        return None
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return {
        "panels": [set(r["last_step_panel"]) for r in rows],
        "seeds":  [r["seed"] for r in rows],
        "sizes":  [len(r["last_step_panel"]) for r in rows],
        "auc":    [r.get("test_auc") for r in rows],
        "step":   [r.get("recommended_step_name") or "n/a" for r in rows],
    }


def jackknife(panels, pool, fn):
    """Estimate and 95% delete-one interval over seeds."""
    full = fn(_agreement(panels, pool))
    if full is None:
        return None, None, None
    n = len(panels)
    loo = []
    for i in range(n):
        v = fn(_agreement([p for j, p in enumerate(panels) if j != i], pool))
        if v is not None:
            loo.append(float(v))
    if len(loo) < 2:
        return float(full), None, None
    bar = float(np.mean(loo))
    se = sqrt((n - 1) / n * float(np.sum((np.array(loo) - bar) ** 2)))
    return float(full), float(full) - Z * se, float(full) + Z * se


def mean_ci(values):
    """Mean and 95% interval over seeds for a per-seed quantity."""
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    if len(v) < 2:
        return (float(v[0]) if v else None), None, None
    m = float(np.mean(v))
    se = float(np.std(v, ddof=1)) / sqrt(len(v))
    return m, m - Z * se, m + Z * se


def fmt(v, lo, hi, d=3):
    if v is None:
        return "n/a"
    if lo is None:
        return f"{v:.{d}f}"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def separated(a, b):
    """True when two intervals do not overlap. Unknown counts as no."""
    (_, alo, ahi), (_, blo, bhi) = a, b
    if None in (alo, blo):
        return False
    return ahi < blo or bhi < alo



def nested_per_seed(tier):
    """Mean held-out AUC of the recommended panel, one value per seed.

    Each file is one full nested run at one ``random_seed``: five outer folds,
    with every step scored on the fold that selected none of it. The seed's
    number is the mean over its own folds, so the spread across seeds is what
    V8 compares against the spread of Arm A's single held-out score.
    """
    out = {}
    if not NESTED.is_dir():
        return out
    for f in sorted(NESTED.glob(f"results_nested_{tier}_seed*.csv")):
        d = pd.read_csv(f)
        rec = d[d["recommended"]]
        if rec.empty:
            continue
        out[int(f.stem.split("seed")[1])] = float(rec["outer_auc"].mean())
    return out


def section8(get, ready, auc_by_tier):
    """The fifth arm, registered in section 8 after the first four settled."""
    print()
    print("#" * 92)
    print("SECTION 8: ARM C AND THE NESTED HALF, PREDICTIONS V5 TO V8")
    print("#" * 92)

    print()
    print(f"V5  Arm C near Arm B: recurrent within {V5_BAND:.0f} points, "
          f"Kuncheva below {V5_CEILING}")
    print("    The registered fail clause is one-sided, failing only on a fall "
          "of more than")
    print("    10 points, while the headline sentence reads two-sided. Both are "
          "printed.")
    print("    The mis-specification is mine, recorded rather than resolved in "
          "my favour.")
    for tier in POOL:
        if not ready(tier, "armB", "armC"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        b, c = get(tier, "armB", "recurrent %"), get(tier, "armC", "recurrent %")
        k = get(tier, "armC", "Kuncheva")
        d = c[0] - b[0]
        one = "holds" if d > -V5_BAND and k[0] < V5_CEILING else "FAILS"
        two = "holds" if abs(d) <= V5_BAND and k[0] < V5_CEILING else "FAILS"
        print(f"  {tier:10s} recurrent {b[0]:.1f}% -> {c[0]:.1f}% ({d:+.1f}); "
              f"Kuncheva {k[0]:.3f};  one-sided {one}, two-sided {two}")

    print()
    print(f"V6  Arm C gains at least {V6_MIN_GAIN:.0f} points of recurrent "
          "fraction over the Arm A baseline")
    for tier in POOL:
        if not ready(tier, "armA", "armC"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        a, c = get(tier, "armA", "recurrent %"), get(tier, "armC", "recurrent %")
        d = c[0] - a[0]
        print(f"  {tier:10s} {a[0]:.1f}% -> {c[0]:.1f}%  ({d:+.1f})  "
              f"{'holds' if d >= V6_MIN_GAIN else 'FAILS'}"
              f"{', separated' if separated(a, c) else ', intervals overlap'}")

    print()
    print("V7  Arm C's panel is at or above Arm B's")
    for tier in POOL:
        if not ready(tier, "armB", "armC"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        b, c = get(tier, "armB", "panel size"), get(tier, "armC", "panel size")
        print(f"  {tier:10s} {b[0]:.1f} -> {c[0]:.1f} features  "
              f"({c[0] - b[0]:+.1f})  {'holds' if c[0] >= b[0] else 'FAILS'}")

    print()
    print("V8  the nested estimate moves less across seeds than one held-out "
          "split does")
    for tier in POOL:
        nest = nested_per_seed(tier)
        a = auc_by_tier.get(tier) or []
        if len(nest) < N_SEEDS or len(a) < N_SEEDS:
            print(f"  {tier:10s} waiting: nested {len(nest)} of {N_SEEDS}, "
                  f"held-out {len(a)} of {N_SEEDS}")
            continue
        vals = [nest[k] for k in sorted(nest)]
        ns, nm = float(np.std(vals, ddof=1)), float(np.mean(vals))
        hs, hm = float(np.std(a, ddof=1)), float(np.mean(a))
        ratio = (ns / hs) if hs else float("inf")
        print(f"  {tier:10s} held-out {hm:.4f} sd {hs:.4f}  ->  "
              f"nested {nm:.4f} sd {ns:.4f}   ({ratio:.2f}x the spread)  "
              f"{'holds' if ns < hs else 'FAILS'}")
        print(f"             nested per seed: "
              + ", ".join(f"{k}:{nest[k]:.4f}" for k in sorted(nest)))
        print(f"             held-out per seed: "
              + ", ".join(f"{v:.4f}" for v in a))


def section12(get, ready):
    """The model sweep on top of Arm C, registered in section 11 as V9 to V11.

    The question section 8 left open. Four of the first five arms moved
    nothing, and the explanation offered for the two model-count arms was that
    the split was drowning them: averaging more replicates cannot help while
    the rows being averaged over keep changing. Arm C stops the rows changing,
    so if that explanation was right, more models should finally pay here.
    """
    print()
    print("#" * 92)
    print("SECTION 12: MORE MODELS ON TOP OF ARM C, PREDICTIONS V9 TO V11")
    print("#" * 92)

    print()
    print("V9  Kuncheva higher at armC_m25 than armC, and at armC_m10 than "
          "armC, on both cohorts")
    for tier in POOL:
        if not ready(tier, "armC", "armC_m10", "armC_m25"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        base = get(tier, "armC", "Kuncheva")
        parts = []
        for arm in ("armC_m10", "armC_m25"):
            c = get(tier, arm, "Kuncheva")
            parts.append(f"{arm} {base[0]:.3f} -> {c[0]:.3f} "
                         f"({'up' if c[0] > base[0] else 'NOT UP'}"
                         f"{', separated' if separated(base, c) else ''})")
        print(f"  {tier:10s} " + "; ".join(parts))

    print()
    print("V10 on any seed whose panel lengthens, Step 2's output is 29 to 31 "
          "features")
    print("    FAILS. Registered against the per-step validation table, which")
    print("    select_on_all_data switches off; run_seed now records each")
    print("    step's output size directly, for every arm. On OV seed 5, the")
    print("    one seed whose panel lengthens at 25 models, Step 2 returned")
    print("    107 features, not 29 to 31, and the Step 3 entry gate of 30 was")
    print("    never approached. The mechanism is that stricter unanimity at")
    print("    Step 2 returns a smaller, purer candidate set (121 features at")
    print("    5 replicates, 107 at 25), within which a larger SHARE clears")
    print("    Step 3's agreement bar at the same 0.6 level: 12 of 107 against")
    print("    10 of 121. Run v10_probe.py to reproduce.")

    print()
    print(f"V11 Kuncheva stays below {V11_COMPARATOR} even at 25 models on "
          "every row")
    for tier in POOL:
        if not ready(tier, "armC", "armC_m10", "armC_m25"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        best = max(get(tier, a, "Kuncheva")[0]
                   for a in ("armC", "armC_m10", "armC_m25"))
        print(f"  {tier:10s} best of the three {best:.3f}  "
              f"{'BELOW, V11 holds' if best < V11_COMPARATOR else 'ABOVE, V11 FAILS'}"
              f"   (comparators reach {V11_COMPARATOR} and above)")

    print()
    print("  Every cell, so the direction is readable rather than asserted:")
    for tier in POOL:
        for arm in ("armC", "armC_m10", "armC_m25"):
            if not ready(tier, arm):
                continue
            parts = []
            for m in ("Kuncheva", "recurrent %", "panel size"):
                v, lo, hi = get(tier, arm, m)
                if v is not None:
                    parts.append(f"{m} {v:.3f}")
            print(f"    {tier:10s} {arm:9s} " + "; ".join(parts))


def main():
    est = {}        # (tier, arm, metric) -> (value, lo, hi)
    present = {}
    auc_by_tier = {}    # Arm A per-seed held-out AUC, for V8

    for tier, pool in POOL.items():
        print("=" * 92)
        print(f"{tier}   (pool {pool} features)")
        print("=" * 92)
        data = {arm: load(tier, arm) for arm, _ in ARMS}
        missing = [a for a, _ in ARMS if not data[a]]
        if missing:
            print(f"  not yet on disk: {', '.join(missing)}")

        # Only arms that have run the full protocol are compared. Reading a
        # part-finished arm against a finished one scores it against a weaker
        # bar, for the reason in load(), and restricting both to the seeds
        # they share does not rescue it: at two shared seeds the recurrent
        # set is "in at least 1 of 2 panels", which is every feature either
        # seed chose, so every arm reads 100% and the comparison says
        # nothing. A short arm is therefore displayed and set aside.
        cdata = {arm: d for arm, _ in ARMS
                 if (d := data[arm]) and len(d["seeds"]) == N_SEEDS}
        short = [a for a, _ in ARMS
                 if data[a] and len(data[a]["seeds"]) < N_SEEDS]
        if short:
            counts = ", ".join(f"{a} {len(data[a]['seeds'])} of {N_SEEDS}"
                               for a in short)
            print(f"  still running, shown but not compared: {counts}")
        present[tier] = list(cdata)
        if (aa := cdata.get("armA")):
            auc_by_tier[tier] = [x for x in aa["auc"]
                                 if x is not None and np.isfinite(x)]

        for arm, label in ARMS:
            d = data[arm]
            if not d:
                continue
            print(f"\n  {arm}  ({label}, {len(d['panels'])} seeds)")
            for mname, fn in METRICS.items():
                v, lo, hi = jackknife(d["panels"], pool, fn)
                print(f"    {mname:16s} {fmt(v, lo, hi):>30s}")
                c = cdata.get(arm)
                est[(tier, arm, mname)] = (jackknife(c["panels"], pool, fn)
                                           if c else (None, None, None))
            for key, label2, dg in (("sizes", "panel size", 1),
                                    ("auc", "held-out AUC", 4)):
                v, lo, hi = mean_ci(d[key])
                print(f"    {label2:16s} {fmt(v, lo, hi, dg):>30s}")
                c = cdata.get(arm)
                est[(tier, arm, label2)] = (mean_ci(c[key]) if c
                                            else (None, None, None))
            print(f"    {'step per seed':16s} {', '.join(str(s) for s in d['step'])}")
        print()

    # ------------------------------------------------------------ predictions
    print("#" * 92)
    print("THE FOUR PREDICTIONS, AS WRITTEN BEFORE ANY ARM RAN")
    print("#" * 92)

    def get(tier, arm, metric):
        return est.get((tier, arm, metric), (None, None, None))

    def ready(tier, *arms):
        return all(a in present.get(tier, []) for a in arms)

    # V1: more models improves reproducibility
    print("\nV1  recurrent fraction and Kuncheva both higher at m25 than at 5 models")
    for tier in POOL:
        if not ready(tier, "armA", "armA_m25"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        verdict = []
        for m in ("recurrent %", "Kuncheva"):
            b, c = get(tier, "armA", m), get(tier, "armA_m25", m)
            better = c[0] > b[0]
            verdict.append(f"{m} {b[0]:.3f} -> {c[0]:.3f} "
                           f"({'up' if better else 'not up'}"
                           f"{', separated' if separated(b, c) else ''})")
        print(f"  {tier:10s} " + "; ".join(verdict))

    # V2: it costs nothing it was not already costing
    print("\nV2  at m25, panel size, trustworthy share and held-out AUC all within "
          "the baseline interval,\n    and AUC not lower by more than "
          f"{AUC_TOLERANCE}")
    for tier in POOL:
        if not ready(tier, "armA", "armA_m25"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        notes = []
        for m in ("panel size", "trustworthy %", "held-out AUC"):
            b, c = get(tier, "armA", m), get(tier, "armA_m25", m)
            if c[0] is None or b[0] is None:
                notes.append(f"{m} n/a")
                continue
            notes.append(f"{m} {'moved outside' if separated(b, c) else 'within'}")
        b, c = get(tier, "armA", "held-out AUC"), get(tier, "armA_m25", "held-out AUC")
        if None not in (b[0], c[0]):
            drop = b[0] - c[0]
            notes.append(f"AUC change {-drop:+.4f}"
                         f"{'  BREACH' if drop > AUC_TOLERANCE else ''}")
        print(f"  {tier:10s} " + "; ".join(notes))

    # V3: the improvement is small relative to the problem
    print(f"\nV3  recurrent fraction stays below {RECURRENT_CEILING:.0f}% even at m25")
    for tier in POOL:
        if not ready(tier, "armA_m25"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        v, lo, hi = get(tier, "armA_m25", "recurrent %")
        print(f"  {tier:10s} {v:.1f}% "
              f"{'BELOW, V3 holds' if v < RECURRENT_CEILING else 'ABOVE, V3 FAILS'}"
              f"   (interval {fmt(v, lo, hi, 1)})")

    # V4: the split dominates the models
    print("\nV4  armB recurrent fraction above armA by more than the five-seed "
          "interval")
    for tier in POOL:
        if not ready(tier, "armA", "armB"):
            print(f"  {tier:10s} waiting on an arm")
            continue
        b, c = get(tier, "armA", "recurrent %"), get(tier, "armB", "recurrent %")
        print(f"  {tier:10s} {b[0]:.1f}% -> {c[0]:.1f}%  "
              f"{'separated, V4 holds' if separated(b, c) and c[0] > b[0] else 'intervals overlap'}")

    section8(get, ready, auc_by_tier)
    section12(get, ready)

    # ------------------------------------------------------- the free lever
    print("\n" + "#" * 92)
    print("IS ANY OF IT FREE? m10 and t50 against the baseline")
    print("#" * 92)
    for tier in POOL:
        for arm in ("armA_m10", "armA_t50"):
            if not ready(tier, "armA", arm):
                continue
            parts = []
            for m in ("recurrent %", "Kuncheva", "panel size", "held-out AUC"):
                b, c = get(tier, "armA", m), get(tier, arm, m)
                if None in (b[0], c[0]):
                    continue
                d = c[0] - b[0]
                parts.append(f"{m} {d:+.3f}"
                             f"{' (separated)' if separated(b, c) else ''}")
            print(f"  {tier:10s} {arm:9s} " + "; ".join(parts))
    print()


if __name__ == "__main__":
    main()
