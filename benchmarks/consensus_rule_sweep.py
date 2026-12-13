"""
Is deciding what to DROP more seed-reproducible than deciding what to KEEP?

The question came from an observation worth taking seriously: LASSO and elastic
net remove features rather than admit them, and on a fixed design they are
almost perfectly reproducible (section 10.9), while SelectOmics admits features
by consensus and is not.

One part of the question answers itself. A feature kept when at least r of n
replicates vote for it is a feature dropped when more than n - r vote against
it: the two statements describe the same set, so inverting the polarity of the
rule cannot change a single panel. relax_consensus_intersection already walks
r from n down to 1, so the whole drop-side ladder is already reachable from the
keep side. This harness asserts that identity per rung rather than assuming it.

What is not a tautology, and is what the question is really about:

  1. Where on that ladder the cut sits. Today it is wherever the feature floor
     first lands, so panel length chooses the agreement level rather than the
     other way round.
  2. Whether the two stages are intersected or unioned. allow_union_rung
     exists but fires only as a rescue when the intersection underfills.
  3. Whether to binarise each replicate at all. Each replicate's continuous
     importance is thresholded at a percentile, then the binary votes are
     counted, then the stages are intersected: three hard cuts, where LASSO
     makes one on a pooled continuous score. A feature just under the
     percentile in most replicates disappears with no record that it was
     close, and that is a mechanism for seed churn no vote threshold reaches.

Four rules are compared on identical fits, which is what makes this cheap: the
replicate importances are captured once per seed and every rule is evaluated
offline from them.

  keep_int   votes >= r in EVERY stage          (current behaviour)
  keep_uni   votes >= r in AT LEAST ONE stage   (the union ladder, unconditional)
  pool_int   mean importance over replicates, thresholded once, stages intersected
  pool_uni   the same, stages unioned

Step 3 is off. The object under study is the panel Step 2's consensus rule
produces; Step 3 is a separate mechanism that runs after it. Selection is on
all rows, so split churn is removed and what remains is the rule's own.

Every figure this harness has published came from XGBoost, which is the
package default. ``--algorithm`` runs the same capture under RF, LR or SVM, so
a finding can be checked against the classifier rather than assumed to be a
property of the method. It matters most for the pooled rules: tree importance
is exactly zero for every feature never split on, which is 99% or more of a
wide input, so the percentile search degenerates under XGB and RF and the
pooled mask collapses onto the loosest rung. A linear model's coefficients are
dense, so under LR and SVM the percentile is live and the pooled rules are
testable for the first time.

Usage:
    python consensus_rule_sweep.py --tier synthetic     # the ground-truth tier
    python consensus_rule_sweep.py --tier gbm_mirna
    python consensus_rule_sweep.py --tier ov_mirna
    python consensus_rule_sweep.py --tier synthetic --algorithm LR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from seed_stability import COMMON, OUT, TIERS  # noqa: E402

WORK = OUT / "consensus_rules"
RULES = ("keep_int", "keep_uni", "pool_int", "pool_uni")


def capture_one_seed(data_path: Path, target: str, seed: int,
                     algorithm: str = "XGB") -> Dict:
    """Run Step 1 and Step 2 once, recording every replicate's importances.

    The spy wraps the real voting pass and passes its result straight
    through, so the run it observes is the run the package performs. What it
    keeps is the per-replicate importance arrays and the percentile the
    binary search settled on, which together are everything the four rules
    need.
    """
    import SelectOmics as so
    from SelectOmics.pipeline import SelectOmicsPipeline
    from SelectOmics.selection import step2_regularization as s2

    grabbed: Dict[str, Dict] = {}
    real = s2._run_voting_pass

    def spy(*args, **kw):
        selected, importances, votes = real(*args, **kw)
        grabbed[kw["stage_key"]] = {
            "importances": [np.asarray(a, dtype=float) for a in importances],
            "percentile": float(kw["best_percentile"]),
            "votes": np.asarray(votes, dtype=int),
            "columns": list(kw["X_train"].columns),
        }
        return selected, importances, votes

    s2._run_voting_pass = spy
    try:
        settings = {**COMMON, "algorithm": algorithm}
        cfg = so.SelectOmicsConfig.standard(
            str(data_path), target, random_seed=seed,
            select_on_all_data=True, enable_nested_cv=True,
            enable_step3=False, enable_step_evaluations=False,
            step2_role="terminal", allow_union_rung=False, **settings)
        p = SelectOmicsPipeline(cfg)
        p.load_data()
        p._run_selection_steps()
    finally:
        s2._run_voting_pass = real

    if set(grabbed) != {"l1", "l2"}:
        raise RuntimeError(
            f"captured stages {sorted(grabbed)}, expected l1 and l2")
    return grabbed


def panels_for_seed(grab: Dict, n_models: int) -> Dict[str, Dict[int, List[str]]]:
    """Every rule at every rung, as feature-name lists, from shared fits."""
    from SelectOmics.selection.step2_regularization import _rank_keep_mask

    cols = grab["l1"]["columns"]
    if grab["l2"]["columns"] != cols:
        raise RuntimeError("the two stages disagree on the feature axis")
    names = np.asarray(cols)

    votes = {k: grab[k]["votes"] for k in ("l1", "l2")}
    pooled = {k: _rank_keep_mask(np.mean(grab[k]["importances"], axis=0),
                                 grab[k]["percentile"])
              for k in ("l1", "l2")}

    out: Dict[str, Dict[int, List[str]]] = {r: {} for r in RULES}
    for r in range(n_models, 0, -1):
        ki = (votes["l1"] >= r) & (votes["l2"] >= r)
        ku = (votes["l1"] >= r) | (votes["l2"] >= r)
        out["keep_int"][r] = sorted(names[ki].tolist())
        out["keep_uni"][r] = sorted(names[ku].tolist())

        # The drop-side statement of the same rule, asserted rather than
        # assumed. "Kept by at least r of n in every stage" and "not dropped
        # by more than n - r of n in any stage" are the same set, because
        # votes_keep + votes_drop = n for every feature. If this ever fires,
        # the tautology argument in the docstring is wrong and the whole
        # premise of the sweep needs revisiting.
        dropped = ((n_models - votes["l1"]) > n_models - r) | \
                  ((n_models - votes["l2"]) > n_models - r)
        if set(names[~dropped].tolist()) != set(names[ki].tolist()):
            raise AssertionError(
                f"keep and drop framings disagree at r={r}: "
                f"{len(names[~dropped])} vs {len(names[ki])} features")

    # The pooled rules have no rung: one threshold on a pooled score, once.
    out["pool_int"][0] = sorted(names[pooled["l1"] & pooled["l2"]].tolist())
    out["pool_uni"][0] = sorted(names[pooled["l1"] | pooled["l2"]].tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(TIERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--algorithm", default="XGB",
                    choices=["XGB", "RF", "LR", "SVM"],
                    help="Which classifier drives the consensus stages. The "
                         "default is the one every published figure used; the "
                         "other three test whether those figures are a "
                         "property of the method or of XGBoost.")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    if not args.tier:
        ap.error("--tier is required")

    # XGB keeps the original paths so already-published evidence is not moved
    # or silently re-pathed; every other algorithm gets its own directory.
    tier_dir = WORK / args.tier
    if args.algorithm != "XGB":
        tier_dir = WORK / f"{args.tier}_{args.algorithm.lower()}"
    tier_dir.mkdir(parents=True, exist_ok=True)
    meta = TIERS[args.tier]["build"](tier_dir / "data.csv")
    print(f"{args.tier} [{args.algorithm}]: {meta['n_samples']} samples "
          f"x {meta['n_features']} features")

    n_models = COMMON["n_consensus_models"]
    for seed in args.seeds:
        dest = tier_dir / f"rules_{seed}.json"
        if dest.exists():
            print(f"  seed {seed} already done, skipping")
            continue
        print(f"  seed {seed} ...", end="", flush=True)
        grab = capture_one_seed(tier_dir / "data.csv", meta["target"], seed,
                                algorithm=args.algorithm)
        panels = panels_for_seed(grab, n_models)
        dest.write_text(json.dumps({
            "seed": seed,
            "algorithm": args.algorithm,
            "n_models": n_models,
            "n_features": meta["n_features"],
            "truth": meta.get("truth"),
            "percentiles": {k: grab[k]["percentile"] for k in ("l1", "l2")},
            "panels": {rule: {str(k): v for k, v in d.items()}
                       for rule, d in panels.items()},
        }, indent=2), encoding="utf-8")
        print("  keep_int "
              + str({k: len(v) for k, v in panels["keep_int"].items()})
              + " | pool_int "
              + str({k: len(v) for k, v in panels["pool_int"].items()}))

    print(f"\nwrote {tier_dir}")


if __name__ == "__main__":
    main()
