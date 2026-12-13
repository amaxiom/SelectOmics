"""
Like for like: does selecting on every row steady the comparators too?

Section 10.9 measured SelectOmics selecting on all rows and found it the only
configuration whose agreement separates from its own baseline. That is a claim
about SelectOmics against SelectOmics. It says nothing about LASSO and elastic
net, which had only ever been run on a split, and the rows a split withholds
are equally available to them. If more rows steadies every method, then the
Arm C result is a fact about the protocol and not about SelectOmics, and the
published reproducibility comparison stands where it was.

This reads both arms of both harnesses and reports the same five measures,
each with the delete-one interval over seeds that section 10.2 uses.

Run from package/benchmarks, after:
    python seed_stability.py --tier {gbm_mirna,ov_mirna} --all-data
    python comparator_seed_stability.py --tier <tier> --all-data
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variance_report import METRICS, OUT, fmt, jackknife, load, separated  # noqa: E402

COMP = OUT / "comparators"
# Pool sizes: the comparators see the same matrix SelectOmics does.
TIERS = {"gbm_mirna": 286, "ov_mirna": 286, "brca_mirna": 286,
         "brca_mrna": 34021, "synthetic": 2000}
# SelectOmics has an all-rows arm on these only; the rest are comparators only.
SO_TIERS = ("gbm_mirna", "ov_mirna")


def comparator_panels(tier, arm):
    """{method: [set(panel) per seed]} for one comparator arm, or {}."""
    f = COMP / (f"{tier}.json" if arm == "armA" else f"{tier}_armC.json")
    if not f.is_file():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    runs = sorted(d["runs"], key=lambda r: r["seed"])
    return {m: [set(r["panels"][m]) for r in runs] for m in runs[0]["panels"]}


def row(label, panels, pool):
    out = {}
    for name, fn in METRICS.items():
        out[name] = jackknife(panels, pool, fn)
    out["panel size"] = (float(np.mean([len(p) for p in panels])), None, None)
    return label, out


def main():
    for tier, pool in TIERS.items():
        print("=" * 100)
        print(f"{tier}   (pool {pool} features)")
        print("=" * 100)

        arms = {}
        for arm in ("armA", "armC"):
            for method, panels in comparator_panels(tier, arm).items():
                arms[f"{method} {arm}"] = (panels, pool)
            if tier in SO_TIERS:
                d = load(tier, arm)
                if d and len(d["seeds"]) == 5:
                    arms[f"SelectOmics {arm}"] = (d["panels"], pool)
        if not arms:
            print("  nothing on disk\n")
            continue

        order = [k for k in ("SelectOmics armA", "SelectOmics armC",
                             "LASSO armA", "LASSO armC",
                             "ElasticNet armA", "ElasticNet armC") if k in arms]
        est = {}
        hdr = f"  {'':22s}" + "".join(f"{m:>22s}" for m in METRICS) + f"{'panel':>10s}"
        print(hdr)
        for label in order:
            panels, p = arms[label]
            _, vals = row(label, panels, p)
            est[label] = vals
            line = f"  {label:22s}"
            for m in METRICS:
                v, lo, hi = vals[m]
                line += f"{fmt(v, lo, hi):>22s}"
            line += f"{vals['panel size'][0]:>10.1f}"
            print(line)

        print()
        for method in ("SelectOmics", "LASSO", "ElasticNet"):
            a, c = f"{method} armA", f"{method} armC"
            if a not in est or c not in est:
                continue
            gains, seps = [], 0
            for m in METRICS:
                va, vc = est[a][m], est[c][m]
                if va[0] is None or vc[0] is None:
                    continue
                gains.append(f"{m} {vc[0] - va[0]:+.3f}")
                seps += bool(separated(va, vc) and vc[0] > va[0])
            print(f"  {method:12s} all rows vs split: " + "; ".join(gains))
            print(f"  {'':12s} intervals separating, all rows ahead: {seps} of 5")
        print()


if __name__ == "__main__":
    main()
