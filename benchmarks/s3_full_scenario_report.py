"""Does Step 3 alone really beat the composed pipeline under logistic regression?

`ALGORITHM_VERIFICATION.md` section 8.3 reported `SO_S3_only` at F1 0.937
against the full pipeline's 0.648 under `algorithm="LR"`, a lead of 0.29. That
rested on 10 trials across the two scenarios in `ABLATION_SCENARIOS`, which are
among the hardest in the set, so it was flagged as a lead to follow rather than
a result. This runs the arm on all 13 scenarios and settles it.

Run first:

    python benchmark_synthetic.py --full --thorough --seeds 5 --algorithm LR \\
        --skip-comparators --ablation-everywhere SO_S3_only \\
        --output results_s3_full_lr

The run repeats `SelectOmics` and `SO_S1->2`, which the earlier LR run already
holds. That is deliberate: identical settings and seeds should reproduce
identical numbers, so those rows are a consistency check on the new flags
rather than waste. This script checks them before reading anything else, and
refuses to report if they disagree.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent

NEW = _HERE / "results_s3_full_lr" / "benchmark_raw.csv"
OLD_LR = _HERE / "results_full_5seed_lr" / "benchmark_raw.csv"
BASE = _HERE / "results_full_5seed" / "benchmark_raw.csv"

# No informative features, so F1 is undefined rather than zero.
NO_TRUTH = ("null_control",)
SHARED_ARMS = ("SelectOmics", "SO_S1->2")

# Below this, p is more than ten times n and the raw matrix is singular for a
# linear model. The split is read off the scenario metadata in the results, not
# hardcoded per scenario, so changing a scenario's shape moves it automatically.
WELL_CONDITIONED = 0.1


def load(p: Path) -> pd.DataFrame | None:
    if not p.is_file():
        return None
    d = pd.read_csv(p)
    return d[~d.scenario.isin(NO_TRUTH)]


def consistency(new: pd.DataFrame, old: pd.DataFrame) -> bool:
    """The repeated arms must reproduce, or nothing below can be trusted."""
    print("=" * 94)
    print("CONSISTENCY: do the repeated arms reproduce the earlier LR run?")
    print("=" * 94)
    ok = True
    print(f"  {'arm':14s} {'scenarios':>10s} {'new F1':>9s} {'old F1':>9s} "
          f"{'max |diff|':>11s}")
    print("  " + "-" * 60)
    for arm in SHARED_ARMS:
        a = new[new.method == arm].groupby("scenario").f1.mean()
        b = old[old.method == arm].groupby("scenario").f1.mean()
        common = a.index.intersection(b.index)
        if not len(common):
            print(f"  {arm:14s} no overlap")
            ok = False
            continue
        diff = (a[common] - b[common]).abs().max()
        print(f"  {arm:14s} {len(common):10d} {a[common].mean():9.3f} "
              f"{b[common].mean():9.3f} {diff:11.4f}")
        if diff > 1e-6:
            ok = False
    print()
    if ok:
        print("  Reproduced exactly. The new flags did not perturb the run.")
    else:
        print("  DISAGREEMENT. The repeated arms did not reproduce, so the")
        print("  comparison below is not sound. Investigate before quoting it.")
    print()
    return ok


def verdict(new: pd.DataFrame, base: pd.DataFrame | None) -> None:
    s3 = new[new.method == "SO_S3_only"]
    full = new[new.method == "SelectOmics"]

    # A pass-through is not a Step 3 result. The earlier figures were checked
    # for this and were clean, but the raw matrix differs per scenario, so it
    # is re-checked here rather than assumed.
    skipped = s3.steps_skipped.notna().sum() if "steps_skipped" in s3 else 0
    print("=" * 94)
    print("SO_S3_only vs the full pipeline, all scenarios, algorithm=LR")
    print("=" * 94)
    print(f"  Step 3 pass-throughs among the {len(s3)} SO_S3_only trials: "
          f"{skipped}")
    if skipped:
        print("  Those rows are NOT Step 3 results and are excluded below.")
        s3 = s3[s3.steps_skipped.isna()]
    print()

    rfecv = (base[base.method == "RFECV"].groupby("scenario").f1.mean()
             if base is not None else None)

    hdr = (f"  {'scenario':24s} {'S3 only':>9s} {'pipeline':>9s} "
           f"{'delta':>8s} {'RFECV':>8s}  who wins")
    print(hdr)
    print("  " + "-" * (len(hdr) + 2))
    a = s3.groupby("scenario").f1.mean()
    b = full.groupby("scenario").f1.mean()
    s3_wins = 0
    for sc in sorted(set(a.index) & set(b.index)):
        d = a[sc] - b[sc]
        if d > 0:
            s3_wins += 1
        r = (f"{rfecv[sc]:8.3f}" if rfecv is not None and sc in rfecv.index
             else f"{'n/a':>8s}")
        print(f"  {sc:24s} {a[sc]:9.3f} {b[sc]:9.3f} {d:+8.3f} {r}  "
              + ("S3 only" if d > 0 else "pipeline"))
    n = len(set(a.index) & set(b.index))
    print()
    print(f"  SO_S3_only mean {a.mean():.3f}   full pipeline mean "
          f"{b.mean():.3f}   delta {a.mean() - b.mean():+.3f}")
    print(f"  SO_S3_only wins {s3_wins} of {n} scenarios")
    print()
    print("  Against the two-scenario figure this was flagged on:")
    for sc in ("adversarial_easy", "omics_tiny_n"):
        if sc in a.index and sc in b.index:
            print(f"    {sc:20s} S3 {a[sc]:.3f}  pipeline {b[sc]:.3f}")
    print()


def regimes(new: pd.DataFrame) -> None:
    """The mean hides a sign change. Split it on n/p."""
    f1 = (new.pivot_table(index="scenario", columns="method", values="f1",
                          aggfunc="mean"))
    meta = new.groupby("scenario").agg(n=("n_samples", "mean"),
                                       p=("n_features", "mean"),
                                       rho=("within_block_corr", "mean"))
    t = meta.join(f1)
    if "SO_S3_only" not in t or "SelectOmics" not in t:
        return
    t["np"] = t.n / t.p
    t["delta"] = t["SO_S3_only"] - t["SelectOmics"]
    t = t.sort_values("np", ascending=False)

    print("=" * 94)
    print("Does the sign depend on dimensionality?")
    print("=" * 94)
    print(f"  {'scenario':24s} {'n':>6s} {'p':>7s} {'n/p':>6s} {'rho':>5s} "
          f"{'pipe':>7s} {'S3':>7s} {'delta':>8s}")
    print("  " + "-" * 76)
    for sc, r in t.iterrows():
        print(f"  {sc:24s} {r.n:6.0f} {r.p:7.0f} {r['np']:6.2f} {r.rho:5.2f} "
              f"{r['SelectOmics']:7.3f} {r['SO_S3_only']:7.3f} {r.delta:+8.3f}")
    print()
    for label, mask in (("n/p >= %.1f" % WELL_CONDITIONED,
                         t["np"] >= WELL_CONDITIONED),
                        ("n/p <  %.1f" % WELL_CONDITIONED,
                         t["np"] < WELL_CONDITIONED)):
        g = t[mask]
        if not len(g):
            continue
        print(f"  {label}: {len(g)} scenarios   pipeline "
              f"{g['SelectOmics'].mean():.3f}   S3 only "
              f"{g['SO_S3_only'].mean():.3f}   delta {g.delta.mean():+.3f}   "
              f"S3 wins {(g.delta > 0).sum()} of {len(g)}")
    print()


def cost(new: pd.DataFrame, raw: pd.DataFrame) -> None:
    """F1 alone hides what the arm pays for its recall."""
    print("=" * 94)
    print("What the F1 is bought with")
    print("=" * 94)
    nc = raw[raw.scenario.isin(NO_TRUTH)]
    print(f"  {'arm':14s} {'precision':>10s} {'recall':>8s} {'n sel':>7s} "
          f"{'stability':>10s} {'FP on null':>11s}")
    print("  " + "-" * 66)
    for arm in ("SelectOmics", "SO_S1->2", "SO_S3_only"):
        a = new[new.method == arm]
        if not len(a):
            continue
        # Mean of per-scenario means, so a scenario counts once however many
        # seeds it ran.
        g = a.groupby("scenario")[["precision", "recall", "n_selected",
                                   "kuncheva_stability"]].mean()
        fp = nc[nc.method == arm].n_selected.mean()
        fp_s = f"{fp:11.1f}" if fp == fp else f"{'n/a':>11s}"
        print(f"  {arm:14s} {g.precision.mean():10.3f} {g.recall.mean():8.3f} "
              f"{g.n_selected.mean():7.1f} "
              f"{g.kuncheva_stability.mean():10.3f}" + fp_s)
    print()
    s3 = new[new.method == "SO_S3_only"]
    perfect = int((s3.recall == 1.0).sum())
    print(f"  SO_S3_only recall is exactly 1.000 in {perfect} of {len(s3)} "
          f"trials. Read that")
    print("  with care: ground truth is the single lead feature of each")
    print("  informative correlated block, so any method that keeps a superset")
    print("  spanning every block scores perfect recall. Widest panel kept for")
    if len(s3):
        w = s3.loc[s3.n_selected.idxmax()]
        print(f"  a correct one: {int(w.n_selected)} features for "
              f"{int(w.n_informative)} informative, on {w.scenario}.")
    print("  Precision is what separates the arms on this design, not recall.")
    print()


def main() -> None:
    new, old, base = load(NEW), load(OLD_LR), load(BASE)
    if new is None:
        print(f"No data yet at {NEW}")
        return
    if old is not None and not consistency(new, old):
        return
    verdict(new, base)
    regimes(new)
    cost(new, pd.read_csv(NEW))


if __name__ == "__main__":
    main()
