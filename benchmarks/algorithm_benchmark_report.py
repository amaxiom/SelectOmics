"""Does the headline benchmark hold under the other three classifiers?

Every figure in ``BENCHMARKS.md`` section 2 came from XGBoost, which is the
package default, so a result that is really a property of gradient-boosted
trees was indistinguishable from a property of the method. This compares the
same 13 scenarios at the same 5 seeds under RF, LR and SVM against the
published XGBoost run.

The comparators do not move. LASSO, ElasticNet, RFECV, SHAP and the rest
define their own estimators and never see ``config.algorithm``, so their rows
are a fixed baseline and only the SelectOmics arms shift. That is what makes
the comparison cheap to read: the question is not "did everything change" but
"does SelectOmics still beat them, and by how much".

Run after:

    python benchmark_synthetic.py --full --thorough --seeds 5 \\
        --algorithm RF --output results_full_5seed_rf

and the same for LR and SVM, then:

    python algorithm_benchmark_report.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent

# The published run is the XGBoost arm; the others sit beside it so that
# re-running one algorithm never overwrites another's evidence.
RUNS = {
    "XGB": "results_full_5seed",
    "RF": "results_full_5seed_rf",
    "LR": "results_full_5seed_lr",
    "SVM": "results_full_5seed_svm",
}

# Arms that answer to config.algorithm. Everything else is a fixed baseline.
SO_ARMS = ("SelectOmics", "SO_S1->2", "SO_S1_only", "SO_S2_only", "SO_S3_only")

# Scenarios with no informative features have no true positives, so F1 is
# undefined there rather than zero.
NO_TRUTH = ("null_control",)


def load(tier: str) -> Optional[pd.DataFrame]:
    p = _HERE / RUNS[tier] / "benchmark_raw.csv"
    if not p.is_file():
        return None
    d = pd.read_csv(p)
    return d[~d.scenario.isin(NO_TRUTH)]


def _mean(d: pd.DataFrame, method: str, col: str) -> float:
    s = d[d.method == method][col]
    return float(s.mean()) if len(s) else float("nan")


def headline(frames: Dict[str, pd.DataFrame]) -> None:
    """Section 2.1 recomputed per algorithm, comparators held fixed."""
    print("=" * 100)
    print("HEADLINE: SelectOmics under each algorithm, against the fixed "
          "comparator baseline")
    print("=" * 100)
    print("  The comparator rows are read from the XGBoost run and do not")
    print("  depend on it: no comparator sees config.algorithm.")
    print()

    base = frames.get("XGB")
    hdr = (f"  {'Method':20s} {'F1':>7s} {'sd':>7s} {'Prec':>7s} "
           f"{'Recall':>7s} {'Kuncheva':>9s} {'n sel':>8s} {'s/trial':>8s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def row(label: str, d: pd.DataFrame, method: str) -> None:
        f1 = d[d.method == method]["f1"]
        if not len(f1):
            return
        print(f"  {label:20s} {f1.mean():7.3f} {f1.std():7.3f} "
              f"{_mean(d, method, 'precision'):7.3f} "
              f"{_mean(d, method, 'recall'):7.3f} "
              f"{_mean(d, method, 'kuncheva_stability'):9.3f} "
              f"{_mean(d, method, 'n_selected'):8.1f} "
              f"{_mean(d, method, 'time_seconds'):8.1f}")

    for tier, d in frames.items():
        row("SelectOmics " + tier, d, "SelectOmics")
    if base is not None:
        print()
        for m in ("SHAP", "LASSO", "RFECV", "ElasticNet", "PermImportance",
                  "RF_Importance", "VarCorr_Baseline"):
            row(m, base, m)
    print()


def per_scenario(frames: Dict[str, pd.DataFrame]) -> None:
    """Who wins each scenario, per algorithm."""
    base = frames.get("XGB")
    if base is None:
        return
    comparators = [m for m in sorted(base.method.unique())
                   if m not in SO_ARMS]
    print("=" * 100)
    print("PER SCENARIO: does SelectOmics still win, and under which "
          "algorithm?")
    print("=" * 100)
    print()
    scen = sorted(base.scenario.unique())
    hdr = f"  {'Scenario':24s} " + " ".join(f"{t:>7s}" for t in frames) + \
          f" {'best rival':>14s} {'':>7s}  verdict"
    print(hdr)
    print("  " + "-" * (len(hdr) + 4))
    wins = {t: 0 for t in frames}
    for sc in scen:
        rival_f1 = {m: base[(base.scenario == sc) & (base.method == m)]["f1"]
                    .mean() for m in comparators}
        rival_f1 = {m: v for m, v in rival_f1.items() if v == v}
        if not rival_f1:
            continue
        best_rival = max(rival_f1, key=rival_f1.get)
        rv = rival_f1[best_rival]
        cells, verdict = [], []
        for t, d in frames.items():
            v = d[(d.scenario == sc) & (d.method == "SelectOmics")]["f1"].mean()
            cells.append(f"{v:7.3f}" if v == v else f"{'n/a':>7s}")
            if v == v and v > rv:
                wins[t] += 1
                verdict.append(t)
        print(f"  {sc:24s} " + " ".join(cells) +
              f" {best_rival:>14s} {rv:7.3f}  "
              + (",".join(verdict) if verdict else "none beat it"))
    print()
    print(f"  Scenarios won against that scenario's best rival, "
          f"out of {len(scen)}:")
    for t, w in wins.items():
        print(f"    {t:5s} {w}")
    print()


def steps(frames: Dict[str, pd.DataFrame]) -> None:
    """The per-step arms, which is where an algorithm difference localises.

    The single-step arms are not run on every scenario: ablating a step is
    only meaningful where the step has something to ablate, so they cover a
    subset. Averaging them over their own scenarios and the full pipeline over
    all thirteen would compare different problems, and the single-step arms
    happen to cover the two the full pipeline finds hardest, which flatters
    them by several tenths of F1. Every row here is therefore restricted to
    the scenarios all five arms share, within each algorithm.
    """
    print("=" * 100)
    print("BY STEP: mean F1 of each SelectOmics arm, on the scenarios all "
          "arms share")
    print("=" * 100)
    print()
    arms = list(SO_ARMS)
    hdr = (f"  {'Algorithm':10s} " + " ".join(f"{a:>12s}" for a in arms)
           + f" {'scenarios':>10s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    shared_note = None
    for t, d in frames.items():
        scored = d[d.f1.notna()]
        shared = set.intersection(*(set(scored[scored.method == a].scenario)
                                    for a in arms))
        if shared_note is None:
            shared_note = sorted(shared)
        m = d[d.scenario.isin(shared)]
        cells = []
        for a in arms:
            v = m[m.method == a]["f1"].mean()
            cells.append(f"{v:12.3f}" if v == v else f"{'n/a':>12s}")
        print(f"  {t:10s} " + " ".join(cells) + f" {len(shared):>10d}")
    print()
    if shared_note:
        print(f"  Shared scenarios: {', '.join(shared_note)}")
    print("  The full-pipeline column here is NOT the headline figure above:")
    print("  that one covers every scenario, this one only the shared ones.")
    print()


def main() -> None:
    frames, missing = {}, []
    for tier in RUNS:
        d = load(tier)
        if d is None:
            missing.append(tier)
        else:
            frames[tier] = d
    if missing:
        print(f"No data yet for: {', '.join(missing)}")
        print("  Run benchmark_synthetic.py --full --thorough --seeds 5 "
              "--algorithm <A> --output " + RUNS[missing[0]])
        print()
    if not frames:
        return
    headline(frames)
    per_scenario(frames)
    steps(frames)


if __name__ == "__main__":
    main()
