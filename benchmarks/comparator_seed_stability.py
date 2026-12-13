"""
Are LASSO and elastic net seed-stable on a fixed cohort?

    python comparator_seed_stability.py --tier synthetic
    python comparator_seed_stability.py --tier brca_mrna
    python comparator_seed_stability.py --tier gbm_mirna --all-data
    python comparator_seed_stability.py --report

The companion to ``seed_stability.py``, which measured SelectOmics only. That
left its headline limitation unearned: a panel that moves with the seed is only
a fault of the method if the comparators hold still. This runs the published
benchmark's own LASSO and elastic-net selectors under the same Arm A protocol,
so for a given seed both arms see the identical train/test split, and reports
the same metrics. Protocol and predictions are declared in
PREREGISTRATION_SEED_STABILITY_COMPARATORS.md.

``--all-data`` is the comparator half of Arm C. Section 10.9 measured
SelectOmics selecting on every row and found it the only configuration
whose agreement separates from its own baseline, but that was not a
like-for-like claim against LASSO and elastic net, which had only ever
been run on a split. The same rows are the comparators' to use, and
whether more of them steadies those methods too is not something the
SelectOmics result answers. This arm answers it: identical cohort,
identical seeds, every row available to selection for all three methods.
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

from seed_stability import COMMON, OUT, TIERS, _agreement  # noqa: E402

WORK = OUT / "comparators"


def selectors():
    """The published benchmark's own comparator implementations, not copies."""
    from benchmark_lgg import ElasticNetSelector, LASSOSelector
    return [LASSOSelector(), ElasticNetSelector()]


def run_seed(data_path: Path, target: str, seed: int,
             all_data: bool = False) -> Dict[str, List[str]]:
    """One seed: build that seed's selection set, then select on it.

    With ``all_data`` the selection set is every row, through the
    package's own ``select_on_all_data`` rather than a bypass, so the
    comparators see exactly the matrix SelectOmics sees in that mode.
    """
    import SelectOmics as so
    from SelectOmics.data.loaders import load_omics_data
    from SelectOmics.data.preprocessing import (create_train_test_split,
                                                prepare_data)

    # enable_nested_cv is required by select_on_all_data and never runs
    # here: this harness calls the splitter and the comparators, never a
    # pipeline. It is set to satisfy the config, not to do anything.
    extra = dict(select_on_all_data=True, enable_nested_cv=True) if all_data else {}
    cfg = so.SelectOmicsConfig.standard(str(data_path), target,
                                        random_seed=seed, **COMMON, **extra)
    df = load_omics_data(cfg)
    X_raw, y_raw = prepare_data(df, cfg.target_column)
    X_tr, _X_te, y_tr, _y_te, _classes, _names, _enc, _cv = \
        create_train_test_split(X_raw, y_raw, cfg)

    # The layers are already normalised upstream, so the comparators see the
    # same matrix the published benchmark gives them: no extra standardisation.
    Xv = np.asarray(X_tr, dtype=float)
    cols = list(X_tr.columns)
    out = {}
    for sel in selectors():
        idx = sel.select(Xv, np.asarray(y_tr), seed)
        out[sel.name] = sorted(cols[i] for i in idx)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(TIERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--all-data", action="store_true",
                    help="select on every row, nothing held out, the "
                         "comparator half of Arm C (section 10.9)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    if args.report:
        for f in sorted(WORK.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            print(f"\n=== {f.stem}")
            for method, s in d["summary"].items():
                rec = s["recurrent_set_size"]
                tot = s["distinct_features"]
                print(f"  {method:12s} panels {min(s['panel_sizes'])} to "
                      f"{max(s['panel_sizes'])} | distinct {tot} | recurrent "
                      f"{rec} ({100 * rec / tot:.0f}%) | overlap "
                      f"{s['mean_overlap_coefficient']} | Kuncheva "
                      f"{s['kuncheva_across_seeds']}")
        return

    if not args.tier:
        ap.error("--tier is required unless --report is given")

    arm = "armC" if args.all_data else "armA"
    tier_dir = WORK / (args.tier if arm == "armA" else f"{args.tier}_armC")
    tier_dir.mkdir(parents=True, exist_ok=True)
    data_path = tier_dir / "data.csv"
    meta = TIERS[args.tier]["build"](data_path)
    print(f"{args.tier}: {meta['n_samples']} samples x {meta['n_features']} features")
    if args.all_data:
        print(f"  Arm C: selecting on all {meta['n_samples']} rows, "
              f"nothing held out")

    for seed in args.seeds:
        one = tier_dir / f"result_{seed}.json"
        if one.exists():
            print(f"  seed {seed} already done, skipping")
            continue
        print(f"  seed {seed} ...", end="", flush=True)
        panels = run_seed(data_path, meta["target"], seed, args.all_data)
        one.write_text(json.dumps({"seed": seed, "panels": panels}, indent=2),
                       encoding="utf-8")
        print("  " + ", ".join(f"{k} {len(v)}" for k, v in panels.items()))

    runs = [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(tier_dir.glob("result_*.json"),
                            key=lambda f: int(f.stem.split("_")[1]))]
    if not runs:
        sys.exit("no completed seeds to summarise")

    summary = {}
    truth = set(meta.get("truth") or [])
    for method in runs[0]["panels"]:
        panels = [set(r["panels"][method]) for r in runs]
        if not all(panels):
            print(f"  note: {method} returned an empty selection on at least "
                  f"one seed; sizes {[len(p) for p in panels]}")
        s = _agreement(panels, meta["n_features"])
        s["seeds"] = [r["seed"] for r in runs]
        if truth:
            def prf(sel):
                sel = set(sel)
                tp = len(sel & truth)
                pr = tp / len(sel) if sel else 0.0
                rc = tp / len(truth)
                f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
                return dict(precision=round(pr, 3), recall=round(rc, 3),
                            f1=round(f1, 3))
            freq = {}
            for one in panels:
                for g in one:
                    freq[g] = freq.get(g, 0) + 1
            k = len(panels)
            s["ground_truth"] = {
                "per_seed": [prf(p) for p in panels],
                "core": prf(s["core"]),
                "recurrent_set": prf([g for g, n in freq.items() if n >= k - 1]),
            }
        summary[method] = s

    dest = WORK / (f"{args.tier}.json" if arm == "armA"
                   else f"{args.tier}_armC.json")
    dest.write_text(json.dumps(
        {"tier": args.tier, "arm": arm,
         "meta": {k: v for k, v in meta.items() if k != "truth"},
         "truth": meta.get("truth"), "runs": runs, "summary": summary},
        indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({len(runs)} seeds)")
    for method, s in summary.items():
        print(f"  {method:12s} distinct {s['distinct_features']}, recurrent "
              f"{s['recurrent_set_size']}, overlap "
              f"{s['mean_overlap_coefficient']}, Kuncheva "
              f"{s['kuncheva_across_seeds']}")


if __name__ == "__main__":
    main()
