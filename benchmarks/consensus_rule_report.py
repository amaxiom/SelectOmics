"""
Score the four consensus rules of consensus_rule_sweep.py against each other.

Three outcome families, because the rules trade between them and a single
number would hide the trade:

  shape        mean panel size across seeds
  correctness  precision, recall and F1 against planted truth, where there is
               truth to compare against
  stability    agreement across the five seeds, each with the delete-one
               interval of section 10.2, and beside it the width-matched null
               for a panel of that length. The null is not decoration: longer
               panels agree more by chance, and every rule here that keeps
               more features is also a rule whose chance level is higher, so
               a raw agreement gain means nothing until it is subtracted.

The row the current package would deliver is marked, and the landing is
obtained by calling relax_consensus_intersection rather than reimplementing
it. That distinction cost a round of wrong figures: an earlier version of this
module reimplemented the rule and omitted min_consensus, which Step 2 passes
through at its default of 0.4. With 5 models that stops the descent at 2 of 5,
so the bottom rung this module once reported as the landing is one no run
reaches. Ask the package; do not model it.

Run from package/benchmarks after consensus_rule_sweep.py.
"""
from __future__ import annotations

import json
import sys
import math
from math import sqrt
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from seed_stability import _agreement  # noqa: E402

from SelectOmics.config import SelectOmicsConfig  # noqa: E402
from SelectOmics.utils.helpers import (  # noqa: E402
    relax_consensus_intersection,
)

WORK = _HERE / "results_seed_stability" / "consensus_rules"
RULES = ("keep_int", "keep_uni", "pool_int", "pool_uni")
# Truth-bearing tiers first, and both of them, because precision and recall
# only exist there and a finding on one generator is a finding about that
# generator. The two differ in how the signal is attached: additive mean
# shifts on the leads, versus signal carried only by lead PAIRS.
#
# Then the same two under the other three classifiers. Every figure this
# harness published came from XGBoost, which is the package default, so a
# finding that is really a property of gradient-boosted trees would have been
# indistinguishable from a property of the method. A tier with no data on disk
# is skipped, so this list can name runs that have not been made yet.
_TRUTH = ("synthetic", "synthetic_interaction")
SWEPT = (_TRUTH + ("gbm_mirna", "ov_mirna")
         + tuple(f"{t}_{a}" for a in ("rf", "lr", "svm") for t in _TRUTH))
Z = 1.959963984540054

# Read off the config class rather than written down here. An earlier version
# of this module hardcoded the floor and omitted min_consensus entirely, and
# the landing it reported was therefore not the landing the package produces:
# with the brake at its default the descent stops at 2 of 5 and never reaches
# the bottom rung, so every "where the ladder lands" figure was describing
# min_consensus=None instead. Taking both from the config removes the chance
# of that drifting again.
DEFAULT_FLOOR = SelectOmicsConfig.min_features_floor
DEFAULT_BRAKE = SelectOmicsConfig.min_consensus


def width_null(k: float, p: int, n_seeds: int = 5) -> float:
    """Expected recurrent percentage for n_seeds random panels of width k.

    "Recurrent" is the section 10.2 definition, in at least n - 1 of n
    panels, conditioned on appearing at all, which is what the observed
    figure is divided by too.
    """
    if k <= 0 or p <= 0:
        return 0.0
    q = min(1.0, k / p)
    num = n_seeds * q ** (n_seeds - 1) * (1 - q) + q ** n_seeds
    den = 1 - (1 - q) ** n_seeds
    return 100.0 * num / den if den else 0.0


def prf(sel, truth) -> Dict[str, float]:
    sel, truth = set(sel), set(truth)
    tp = len(sel & truth)
    pr = tp / len(sel) if sel else 0.0
    rc = tp / len(truth) if truth else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"precision": pr, "recall": rc, "f1": f1}


def jk(panels: List[set], pool: int, key) -> tuple:
    """Estimate and delete-one interval over seeds, as section 10.2."""
    full = key(_agreement(panels, pool))
    if full is None:
        return None, None, None
    loo = []
    for i in range(len(panels)):
        v = key(_agreement([p for j, p in enumerate(panels) if j != i], pool))
        if v is not None:
            loo.append(float(v))
    if len(loo) < 2:
        return float(full), None, None
    bar = float(np.mean(loo))
    se = sqrt((len(panels) - 1) / len(panels)
              * float(np.sum((np.array(loo) - bar) ** 2)))
    return float(full), float(full) - Z * se, float(full) + Z * se


def _votes_from_panels(by_rung: Dict[str, List[str]], n_models: int,
                       n_features: int):
    """Rebuild the vote counts the landing rule reads, from recorded panels.

    A feature is in the intersection panel at rung ``r`` exactly when its vote
    count reached ``r`` in BOTH stages, so the largest rung at which it appears
    is ``min(votes_l1, votes_l2)``. Two identical arrays holding that minimum
    reproduce every intersection rung exactly, which is all the ladder reads.
    The stage-level detail is lost, and nothing about the landing depends on
    it.
    """
    names = sorted({c for v in by_rung.values() for c in v})
    idx = {c: i for i, c in enumerate(names)}
    m = np.zeros(max(n_features, len(names)), dtype=int)
    for r in range(1, n_models + 1):
        for c in by_rung.get(str(r), []):
            m[idx[c]] = max(m[idx[c]], r)
    return m, names


def ladder_landing(by_rung: Dict[str, List[str]], n_models: int,
                   n_features: int, floor: int = DEFAULT_FLOOR,
                   brake: Optional[float] = DEFAULT_BRAKE):
    """Where the package's ladder lands, by asking the package.

    Calls ``relax_consensus_intersection`` itself rather than reimplementing
    it. The previous version of this function reimplemented the rule and left
    out ``min_consensus``, which is not optional: Step 2 passes
    ``config.min_consensus`` through whenever ``step2_role`` is 'terminal',
    and at its default of 0.4 with 5 models the descent stops at 2 of 5. A
    landing computed without it is a landing no run produces.

    Returns (votes_required, how, selected_names).
    """
    m, names = _votes_from_panels(by_rung, n_models, n_features)
    res = relax_consensus_intersection(
        [m, m], n_models=n_models, min_features=floor,
        mean_importance=None, min_consensus=brake, allow_union=False)
    chosen = {names[i] for i in np.flatnonzero(res.mask[:len(names)])}
    return int(res.votes_required), res.how, chosen


def load(tier: str) -> List[Dict]:
    d = WORK / tier
    if not d.is_dir():
        return []
    return [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(d.glob("rules_*.json"),
                            key=lambda f: int(f.stem.split("_")[1]))]


def cells(tier: str) -> List[Dict]:
    """Every (rule, rung) cell for one tier, with its three outcome families."""
    runs = load(tier)
    if len(runs) < 2:
        return []
    pool = int(runs[0]["n_features"])
    truth = runs[0].get("truth")
    out = []
    for rule in RULES:
        rungs = sorted({int(k) for r in runs for k in r["panels"][rule]},
                       reverse=True)
        for rung in rungs:
            panels = [set(r["panels"][rule][str(rung)]) for r in runs
                      if str(rung) in r["panels"][rule]]
            if len(panels) < 2:
                continue
            row = {
                "rule": rule, "rung": rung,
                "n": float(np.mean([len(p) for p in panels])),
                "kuncheva": jk(panels, pool,
                               lambda a: a["kuncheva_across_seeds"])[0],
            }
            if truth:
                scored = [prf(p, truth) for p in panels]
                for m in ("precision", "recall", "f1"):
                    row[m] = float(np.mean([s[m] for s in scored]))
            out.append(row)
    return out


def matched_size(tolerance: float = 0.25) -> None:
    """Pair each consensus-to-drop cell with the keep cell nearest in size.

    The comparison that matters. At a matched RUNG the union rule looks far
    better, but it reaches that rung with a longer panel, and in this pipeline
    every apparent reproducibility gain so far has turned out to be a length
    gain in disguise. Pairing by panel size removes that confound, and the
    advantage goes with it.

    ``tolerance`` is the largest size difference accepted as a pair, as a
    fraction of the union cell's size. Pairs wider apart are not comparable
    and are left out rather than reported with a caveat.
    """
    print("#" * 104)
    print("CONSENSUS TO DROP vs CONSENSUS TO KEEP, PAIRED BY PANEL SIZE")
    print("#" * 104)
    print("  Across replicates the two are the same set by arithmetic, which")
    print("  consensus_rule_sweep.py asserts per rung. What is compared here is")
    print("  the stage rule: union is 'dropped only if BOTH stages fall short',")
    print("  intersection is 'dropped if EITHER does', which is what ships.")
    print()
    for tier in SWEPT:
        cl = cells(tier)
        if not cl:
            print(f"  {tier}: no data\n")
            continue
        has_truth = "f1" in cl[0]
        keeps = [c for c in cl if c["rule"] == "keep_int"]
        print(f"  {tier}")
        for c in [c for c in cl if c["rule"] == "keep_uni"]:
            near = min(keeps, key=lambda k: abs(k["n"] - c["n"]))
            if abs(near["n"] - c["n"]) > tolerance * max(c["n"], 1.0):
                continue
            dk = c["kuncheva"] - near["kuncheva"]
            if has_truth:
                df1 = c["f1"] - near["f1"]
                print(f"    drop r{c['rung']} n={c['n']:6.1f} F1 {c['f1']:.3f} "
                      f"K {c['kuncheva']:.3f}   vs   "
                      f"keep r{near['rung']} n={near['n']:6.1f} "
                      f"F1 {near['f1']:.3f} K {near['kuncheva']:.3f}"
                      f"    dF1 {df1:+.3f}  dK {dk:+.3f}")
            else:
                print(f"    drop r{c['rung']} n={c['n']:6.1f} "
                      f"K {c['kuncheva']:.3f}   vs   "
                      f"keep r{near['rung']} n={near['n']:6.1f} "
                      f"K {near['kuncheva']:.3f}    dK {dk:+.3f}")
        print()


def shipped(tier: str, floor: int = DEFAULT_FLOOR) -> Optional[Dict]:
    """Score the panel the package actually delivers, seed by seed.

    The per-rule rows above are each one rung, which describes the delivered
    panel only when every seed happens to land on the same rung. When the
    landings differ, no row describes what ships, and reading the modal row
    instead would quietly report a panel four seeds in five received.

    This assembles each seed's own landing panel and scores those five,
    so the agreement figure is the agreement between the panels delivered
    rather than between five panels held at one rung.
    """
    runs = load(tier)
    if len(runs) < 2:
        return None
    pool = int(runs[0]["n_features"])
    truth = runs[0].get("truth")
    n_models = int(runs[0]["n_models"])
    panels, rungs, hows = [], [], []
    for r in runs:
        by_rung = r["panels"]["keep_int"]
        rung, how, chosen = ladder_landing(by_rung, n_models, pool, floor)
        rungs.append(rung)
        hows.append(how)
        panels.append(chosen)
    row = {"rungs": rungs, "hows": hows, "mixed": len(set(rungs)) > 1,
           "n": float(np.mean([len(p) for p in panels])),
           "kuncheva": jk(panels, pool,
                          lambda a: a["kuncheva_across_seeds"])[0]}
    if truth:
        scored = [prf(p, truth) for p in panels]
        for m in ("precision", "recall", "f1"):
            row[m] = float(np.mean([x[m] for x in scored]))
    return row


def best_rung(tier: str, key: str = "f1") -> Optional[Dict]:
    """The strongest cell of the shipped rule, for the cost of not landing there."""
    cl = [c for c in cells(tier) if c["rule"] == "keep_int" and key in c]
    return max(cl, key=lambda c: c[key]) if cl else None


def landings() -> None:
    """What ships against the best rung available, on the truth-bearing tiers."""
    print("#" * 104)
    print("WHERE THE LADDER LANDS vs THE BEST RUNG IT PASSED")
    print("#" * 104)
    print(f"  min_features_floor={DEFAULT_FLOOR}, "
          f"min_consensus={DEFAULT_BRAKE}, both at their shipped defaults.")
    print("  The descent stops at whichever binds first. On narrow synthetic")
    print("  data that is the BRAKE, not the floor: the floor asks for more")
    print("  features than the data supports at any acceptable agreement, so")
    print("  the outcome is consensus_limited and the package says so.")
    print()
    for tier in SWEPT:
        sh = shipped(tier)
        bs = best_rung(tier)
        if sh is None or bs is None:
            continue
        mix = "  (seeds landed on different rungs)" if sh["mixed"] else ""
        print(f"  {tier}{mix}   outcome {sorted(set(sh['hows']))}")
        print(f"    best rung      r{bs['rung']} n={bs['n']:6.1f} "
              f"P {bs['precision']:.3f} R {bs['recall']:.3f} "
              f"F1 {bs['f1']:.3f} K {bs['kuncheva']:.3f}")
        print(f"    delivered      r{sh['rungs']} n={sh['n']:6.1f} "
              f"P {sh['precision']:.3f} R {sh['recall']:.3f} "
              f"F1 {sh['f1']:.3f} K {sh['kuncheva']:.3f}")
        print(f"    cost           "
              f"dP {sh['precision'] - bs['precision']:+.3f} "
              f"dR {sh['recall'] - bs['recall']:+.3f} "
              f"dF1 {sh['f1'] - bs['f1']:+.3f} "
              f"dK {sh['kuncheva'] - bs['kuncheva']:+.3f}")
        print()


def report() -> None:
    for tier in SWEPT:
        runs = load(tier)
        if len(runs) < 2:
            print(f"{tier}: {len(runs)} seed(s) on disk, skipping\n")
            continue
        pool = int(runs[0]["n_features"])
        truth = runs[0].get("truth")
        n_models = int(runs[0]["n_models"])

        print("=" * 104)
        print(f"{tier}   {len(runs)} seeds, pool {pool} features, "
              f"{n_models} consensus models"
              + ("" if truth else "   (no planted truth)"))
        print("=" * 104)

        # Where the shipped ladder lands, per seed, on the current rule.
        landings, hows = [], []
        for r in runs:
            rung, how, _ = ladder_landing(
                r["panels"]["keep_int"], n_models, pool, DEFAULT_FLOOR)
            landings.append(rung)
            hows.append(how)
        print(f"  the shipped ladder lands at rung {landings} across seeds")
        print(f"  outcome: {sorted(set(hows))}")
        print(f"  settings: min_features_floor={DEFAULT_FLOOR}, "
              f"min_consensus={DEFAULT_BRAKE} "
              f"(the brake stops the descent at "
              f"{max(1, math.ceil(n_models * DEFAULT_BRAKE)) if DEFAULT_BRAKE else 1}"
              f" of {n_models})")
        print()

        hdr = (f"  {'rule':9s} {'rung':>5s} {'panel':>7s}"
               f" {'prec':>6s} {'recall':>7s} {'F1':>6s}"
               f" {'Kuncheva':>22s} {'recurrent %':>22s} {'null %':>8s}")
        print(hdr)
        print("  " + "-" * 100)

        for rule in RULES:
            rungs = sorted({int(k) for r in runs
                            for k in r["panels"][rule]}, reverse=True)
            for rung in rungs:
                panels, sizes, rows = [], [], []
                for r in runs:
                    p = r["panels"][rule].get(str(rung))
                    if p is None:
                        continue
                    panels.append(set(p))
                    sizes.append(len(p))
                    if truth:
                        rows.append(prf(p, truth))
                if len(panels) < 2:
                    continue
                mean_n = float(np.mean(sizes))
                k, klo, khi = jk(panels, pool,
                                 lambda a: a["kuncheva_across_seeds"])
                rec, rlo, rhi = jk(
                    panels, pool,
                    lambda a: (100.0 * a["recurrent_set_size"] / a["union_size"]
                               if a["union_size"] else None))
                if truth:
                    pr = float(np.mean([x["precision"] for x in rows]))
                    rc = float(np.mean([x["recall"] for x in rows]))
                    f1 = float(np.mean([x["f1"] for x in rows]))
                    gt = f" {pr:6.3f} {rc:7.3f} {f1:6.3f}"
                else:
                    gt = f" {'':6s} {'':7s} {'':6s}"

                def fmt(v, lo, hi, d=3):
                    if v is None:
                        return "n/a"
                    if lo is None:
                        return f"{v:.{d}f}"
                    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"

                mark = ""
                if rule == "keep_int" and all(x == rung for x in landings):
                    mark = "  <- shipped"
                label = f"r{rung}" if rung else "once"
                print(f"  {rule:9s} {label:>5s} {mean_n:7.1f}{gt}"
                      f" {fmt(k, klo, khi):>22s}"
                      f" {fmt(rec, rlo, rhi, 1):>22s}"
                      f" {width_null(mean_n, pool):8.4f}{mark}")
            print()
        print()


if __name__ == "__main__":
    report()
    matched_size()
    landings()
