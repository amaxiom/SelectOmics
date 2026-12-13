"""
Is the delivered panel stable across seeds?

    python seed_stability.py --tier synthetic
    python seed_stability.py --tier brca_mrna
    python seed_stability.py --tier gbm_mirna --seeds 1 2 3 4 5
    python seed_stability.py --report

Every stability figure published for this package varies the data: the
synthetic Kuncheva index regenerates the matrix per seed, and the real-data
figures vary the cross-validation fold. This script holds the data fixed and
varies the seed, which is the question asked when the cohort is fixed and the
panel is the deliverable. The protocol and its predictions are declared in
PREREGISTRATION_SEED_STABILITY.md.

Arm A (default) varies ``random_seed`` through the public API, so the split and
the models both move, which is what a user gets by changing the seed. Arm B
(``--fixed-split``) installs one train/test split into every run, so the rows
held out stop moving while everything else the seed drives still moves: the CV
folds are rebuilt per seed by ``make_cv_splitter`` with that seed, and so are
the tuning draws and every replicate bootstrap. Arm B therefore isolates WHICH
ROWS ARE HELD OUT, not the split against the models, and the residual churn it
leaves includes fold and tuning variation as well as replicate variation. It
uses ``_adopt_split``, the same private entry point the package's own nested
cross-validation uses, and that is a declared limitation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
OUT = _HERE / "results_seed_stability"

# Settings the shipped notebooks use, so the panels are comparable with them.
COMMON = dict(algorithm="XGB", n_consensus_models=5, quick_tune_iterations=10,
              n_bootstrap=30, use_gpu=False, create_visualizations=False,
              save_intermediate_results=False, verbose=True)
# verbose=True on purpose: these runs are long, and a background task that
# prints nothing for an hour looks hung. It changes logging only.


# ---------------------------------------------------------------- the tiers

def synthetic_data(path: Path, scenario: str = "omics_standard") -> Dict:
    """One fixed synthetic matrix, with the planted features recorded.

    The build seed is fixed, not the run seed: these harnesses hold the data
    still and vary only ``random_seed``, so the matrix must be identical for
    every seed of every arm.

    ``scenario`` names an entry of ``benchmark_synthetic.SCENARIOS``. Only
    development scenarios belong here; the two holdout scenarios are run once
    for final reporting and a stability sweep would spend them.
    """
    sys.path.insert(0, str(_HERE))
    from benchmark_synthetic import SCENARIOS, make_omics_dataset

    sc = next(s for s in SCENARIOS if s.name == scenario)
    if sc.split != "development":
        raise ValueError(
            f"scenario {scenario!r} is in the {sc.split} split; these sweeps "
            f"run many seeds and would spend a holdout scenario")
    X, y, true_idx = make_omics_dataset(sc, seed=20261005)
    df = X.copy()
    df["Label"] = y
    df.to_csv(path, index=False)
    return {"target": "Label",
            "truth": sorted(X.columns[list(true_idx)]),
            "n_features": X.shape[1], "n_samples": X.shape[0]}


def cohort_layer(path: Path, cohort: str, layer: str) -> Dict:
    """One layer of one MLOmics cohort, through the usual fetcher."""
    sys.path.insert(0, str(_HERE.parent / "examples"))
    from mlomics_data import build_input

    df = build_input(cohort, layer, verbose=False)
    df.to_csv(path, index=False)
    return {"target": "Label", "truth": None,
            "n_features": df.shape[1] - 1, "n_samples": df.shape[0]}


# Two tiers carry planted truth, and they carry it in different ways. The
# interaction tier exists because every precision and recall figure in these
# sweeps otherwise rests on one additive matrix: there each lead feature has a
# marginal mean shift, so a filter scoring features one at a time can find it,
# whereas in the interaction tier the leads predict only in pairs and have
# about zero marginal association. A finding that holds on both is not an
# artefact of the generator's linear-additive assumption.
TIERS = {
    "synthetic":  dict(build=lambda p: synthetic_data(p)),
    "synthetic_interaction": dict(
        build=lambda p: synthetic_data(p, "omics_interaction")),
    "brca_mrna":  dict(build=lambda p: cohort_layer(p, "BRCA", "mRNA")),
    "brca_mirna": dict(build=lambda p: cohort_layer(p, "BRCA", "miRNA")),
    "gbm_mirna":  dict(build=lambda p: cohort_layer(p, "GBM", "miRNA")),
    "ov_mirna":   dict(build=lambda p: cohort_layer(p, "OV", "miRNA")),
}


# ------------------------------------------------------------------ one run

def _plain(v):
    """A JSON-safe scalar: numpy types do not serialise, and NaN is not data."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and v != v:
        return None
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    return str(v)


def run_seed(data_path: Path, target: str, seed: int, work: Path,
             fixed_split=None, extra: Optional[Dict] = None) -> Dict:
    """Run the pipeline once and return the panel it recommends."""
    import SelectOmics as so

    # extra OVERRIDES COMMON rather than adding to it, so an arm can raise a
    # setting COMMON already pins. Splatting both would raise TypeError on any
    # key they share, which is every variance-reduction arm.
    settings = {**COMMON, **(extra or {})}
    cfg = so.SelectOmicsConfig.standard(
        str(data_path), target, random_seed=seed,
        output_dir=str(work / f"seed_{seed}"), **settings)
    pipe = so.SelectOmicsPipeline(cfg)

    if fixed_split is None:
        pipe.run()
        panel = list(pipe.get_recommended_features())
        last = list(pipe.get_selected_features())
        rec = pipe.results.get("recommendation") or {}
        test = (pipe.results.get("final_test") or {}).get("test_auc")
    else:
        # Arm B: install the shared split, then run selection only. There is no
        # recommendation without the validation stage, so the panel is the last
        # step that produced one.
        from SelectOmics.data.preprocessing import make_cv_splitter
        X_tr, X_te, y_tr, y_te, class_names, enc, n_classes = fixed_split
        pipe._adopt_split(X_tr, X_te, y_tr, y_te, class_names, enc,
                          make_cv_splitter(y_tr, n_classes, cfg))
        pipe._assess_sample_size(advise=False)
        pipe._run_selection_steps()
        from SelectOmics.pipeline import _STEP_KEY_TO_NAME
        panel, rec, test = [], {}, None
        for key in ("step3", "step2", "step1"):
            state = pipe.state_tracker.get_step(_STEP_KEY_TO_NAME[key])
            if state is not None:
                panel = list(state.X_train.columns)
                break
        last = panel

    # The table the recommendation chose on, so a step switching between seeds
    # can be read against the margin that decided it.
    comp = (pipe.results.get("validation") or {}).get("comparison_df")
    by_step = {}
    if comp is not None:
        # The spread columns too: the band the one-standard-error rule applies
        # is the widest of the CV standard error, the bootstrap spread and the
        # CI half-width, floored at MIN_SCORE_TOLERANCE, so all three are
        # needed to recompute the band rather than bound it.
        keep = [c for c in ("n_features", "cv_folds", "cv_auc", "cv_std",
                            "loo_auc", "bootstrap_auc", "bootstrap_std",
                            "bootstrap_ci_lower", "bootstrap_ci_upper")
                if c in comp.columns]
        by_step = {str(i): {c: _plain(comp.loc[i, c]) for c in keep}
                   for i in comp.index}

    # Per-step output size and agreement, recorded unconditionally.
    #
    # validation_by_step comes from the validation comparison table, and Arm C
    # does not produce one: select_on_all_data turns the held-out evaluation
    # off, so there is no comparison_df for any seed. That left these files
    # with no answer to "how many features did Step 2 return", which is not an
    # exotic question, and it cost a registered prediction: V10 of
    # PREREGISTRATION_VARIANCE_REDUCTION.md reads Step 2's output off a table
    # the arm it was registered against never writes. This comes straight off
    # the step results instead, so it exists for every arm.
    steps = {}
    for key in ("step1", "step2", "step3"):
        r = pipe.results.get(key) or {}
        if not r:
            continue
        steps[key] = {
            "n_features_out": _plain(r.get("n_features_out")),
            "votes_required": _plain(r.get("votes_required")),
            "agreement": _plain(r.get("agreement")),
            "consensus_outcome": _plain(r.get("consensus_outcome")),
        }

    step1 = pipe.results.get("step1") or {}
    return {
        "steps": steps,
        "validation_by_step": by_step,
        "seed": seed,
        "n_selected": len(panel),
        "panel": sorted(panel),
        # Which step won, and the recommendation's own account of why.
        "recommended_step": _plain(rec.get("step_id")),
        "recommended_step_name": _plain(rec.get("step_name")),
        "quality": _plain(rec.get("quality")),
        "ranking_basis": _plain(rec.get("ranking_basis")),
        "ranking_score": _plain(rec.get("ranking_score")),
        "cv_auc": _plain(rec.get("cv_auc")),
        "selection_optimism_suspected": _plain(rec.get("selection_optimism_suspected")),
        "step1_votes_required": _plain(step1.get("votes_required")),
        # The last completed step as well, so the delivered panel and the end of
        # the pipeline can be scored on the same runs. Tier 1 compared Arm A's
        # recommended panel with Arm B's last step, which was not like for like.
        "n_last_step": len(last),
        "last_step_panel": sorted(last),
        "test_auc": _plain(test),
    }


# ------------------------------------------------------------------ metrics

def jaccard(a: Set, b: Set) -> float:
    return len(a & b) / len(a | b) if (a or b) else float("nan")


def kuncheva(sets: Sequence[Set], p: int) -> float:
    """Kuncheva index, the same definition the other harnesses use."""
    sys.path.insert(0, str(_HERE))
    from benchmark_synthetic import kuncheva_stability

    return kuncheva_stability([set(s) for s in sets], p)


# Mirrors SelectOmics.evaluation.validation, so the band the recommendation
# applied can be recomputed from the table it applied it to.
MIN_SCORE_TOLERANCE = 0.005


def _weighted(m: Dict) -> float:
    """The composite score panels are ranked on, per weighted_validation_score."""
    return 0.5 * m["cv_auc"] + 0.25 * m["loo_auc"] + 0.25 * m["bootstrap_auc"]


def _band_record(run: Dict) -> Dict:
    """
    Why this seed got the panel it got.

    The recommendation keeps every panel within one standard error of the best
    score and then takes the smallest of them, so a step can win by being
    parsimonious rather than by scoring highest. Recomputing the band shows
    which of those happened, and by how much.
    """
    v = run["validation_by_step"]
    w = {k: _weighted(m) for k, m in v.items()}
    top = max(w, key=w.get)
    row = v[top]
    se_cv = (row["cv_std"] / np.sqrt(row["cv_folds"])
             if row.get("cv_folds") else row["cv_std"])
    lo, hi = row.get("bootstrap_ci_lower"), row.get("bootstrap_ci_upper")
    ci_half = ((hi - lo) / 2.0 / 1.96
               if lo is not None and hi is not None and hi > lo else 0.0)
    parts = {"cv": float(se_cv), "bootstrap": float(row.get("bootstrap_std") or 0.0),
             "ci": float(ci_half), "floor": MIN_SCORE_TOLERANCE}
    se = max(parts.values())
    return {
        "seed": run["seed"],
        "top_scoring_step": top,
        "band": round(se, 4),
        "band_set_by": max(parts, key=parts.get),
        "band_parts": {k: round(x, 4) for k, x in parts.items()},
        "scores": {k: round(x, 4) for k, x in sorted(w.items())},
        "gap_to_top": {k: round(w[top] - x, 4) for k, x in sorted(w.items())},
        "inside_band": sorted(k for k in w if w[k] >= w[top] - se),
        "chosen": run.get("recommended_step"),
        "n_selected": run.get("n_selected"),
    }


def _agreement(panels: List[Set], n_features: int) -> Dict:
    """Core, union, spread and both overlap indices for one set of panels."""
    core = set.intersection(*panels) if panels else set()
    union = set.union(*panels) if panels else set()
    sizes = [len(x) for x in panels]

    # An EMPTY panel is a real outcome, not a missing one, and it makes some of
    # these indices undefined rather than zero. A rule that returns nothing has
    # not disagreed with the other seeds; there is no answer to compare. The
    # undefined pairs are therefore dropped from each mean and counted, so an
    # agreement figure is never quietly averaged against a pair that had no
    # agreement to measure.
    #
    # Found on the LR tier, where the intersection at unanimity is empty on
    # four of five seeds of the additive scenario: the overlap coefficient
    # divides by the smaller panel and raised ZeroDivisionError. The two
    # indices have different domains, so they are counted separately. Jaccard
    # needs only ONE non-empty panel, since disjoint sets legitimately score 0;
    # the overlap coefficient needs BOTH.
    pairs = [x for x in (jaccard(a, b) for a, b in combinations(panels, 2))
             if x == x]
    overlap = [len(a & b) / min(len(a), len(b))
               for a, b in combinations(panels, 2) if a and b]
    n_pairs = len(list(combinations(panels, 2)))

    # Index space for Kuncheva: positions in the union of everything seen.
    order = {f: i for i, f in enumerate(sorted(union))}
    ki = kuncheva([{order[f] for f in x} for x in panels], n_features)

    # The overlap coefficient divides by the SMALLER panel, so unlike Jaccard
    # and Kuncheva it is not depressed by a difference in panel size.
    # Recurrence counts how many runs each feature appears in; the recurrent
    # set is the features present in all runs but at most one.
    freq = Counter()
    for one in panels:
        freq.update(one)
    seen = Counter(freq.values())
    k = len(panels)

    return {
        "panel_sizes": sizes,
        "mean_overlap_coefficient": (round(float(np.mean(overlap)), 3)
                                     if overlap else None),
        "n_pairs": n_pairs,
        "n_pairs_overlap_defined": len(overlap),
        "n_pairs_jaccard_defined": len(pairs),
        "n_empty_panels": sum(1 for x in panels if not x),
        "distinct_features": len(freq),
        "recurrence": {str(i): seen.get(i, 0) for i in range(k, 0, -1)},
        "recurrent_set_size": sum(n for i, n in seen.items() if i >= k - 1),
        "panel_size_mean": round(float(np.mean(sizes)), 2),
        "panel_size_range": [min(sizes), max(sizes)],
        "core_size": len(core),
        "union_size": len(union),
        "core_fraction_of_mean_panel": (
            round(len(core) / float(np.mean(sizes)), 3)
            if sizes and float(np.mean(sizes)) > 0 else None),
        "mean_pairwise_jaccard": (round(float(np.mean(pairs)), 3)
                                  if pairs else None),
        "kuncheva_across_seeds": round(ki, 3) if ki == ki else None,
        "core": sorted(core),
    }


def summarise(runs: List[Dict], meta: Dict) -> Dict:
    panels = [set(r["panel"]) for r in runs]
    out = _agreement(panels, meta["n_features"])
    out["seeds"] = [r["seed"] for r in runs]
    out["test_auc"] = [r["test_auc"] for r in runs]
    out["recommended_steps"] = [r.get("recommended_step") for r in runs]
    out["step1_votes_required"] = [r.get("step1_votes_required") for r in runs]

    # The end of the pipeline, scored the same way, where it was recorded. A
    # panel that moves with the seed only because the recommendation switched
    # steps is a different problem from one whose contents move.
    if all(r.get("last_step_panel") for r in runs):
        out["last_step"] = _agreement([set(r["last_step_panel"]) for r in runs],
                                      meta["n_features"])

    # Why the step moved, where the validation table was recorded.
    if all(r.get("validation_by_step") for r in runs):
        out["step_choice"] = [_band_record(r) for r in runs]

    truth = meta.get("truth")
    if truth:
        t = set(truth)
        def prf(sel):
            sel = set(sel)
            tp = len(sel & t)
            pr = tp / len(sel) if sel else 0.0
            rc = tp / len(t) if t else 0.0
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            return dict(precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3))
        def over(sets):
            each = [prf(s) for s in sets]
            return {
                "per_seed": each,
                "mean_precision": round(float(np.mean([x["precision"] for x in each])), 3),
                "mean_recall": round(float(np.mean([x["recall"] for x in each])), 3),
            }
        out["ground_truth"] = {"n_true": len(t), **over(panels),
                               "core": prf(out["core"])}
        if "last_step" in out:
            out["ground_truth"]["last_step"] = {
                **over([set(r["last_step_panel"]) for r in runs]),
                "core": prf(set(out["last_step"]["core"])),
            }
    return out


# --------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(TIERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--fixed-split", action="store_true",
                    help="Arm B: one split for every seed, models vary only.")
    ap.add_argument("--all-data", action="store_true",
                    help="Arm C: select on every row, so no sample is excluded "
                         "by a coin flip and the panel carries no split "
                         "variance at all. This is the shippable form of Arm "
                         "B's finding: a user has one dataset and one split, "
                         "so Arm B cannot be run, but selecting on everything "
                         "and taking performance from nested CV can. No "
                         "held-out AUC is reported, because nothing is held "
                         "out; run_nested_cv() is where performance comes "
                         "from in this configuration.")
    ap.add_argument("--budget", type=float, default=None,
                    help="parsimony_auc_budget: a fixed tolerance for the step "
                         "choice in place of the derived one-standard-error "
                         "band. Results are written to their own arm.")
    ap.add_argument("--holdout", action="store_true",
                    help="enable_holdout_ranking: rank the steps on folds held "
                         "out of the training split, so a panel is not judged "
                         "on the samples its features came from. Results are "
                         "written to their own arm.")
    ap.add_argument("--models", type=int, default=None,
                    help="n_consensus_models. COMMON uses 5 to match the "
                         "shipped notebooks; the package default is 10. More "
                         "replicates average away model noise without changing "
                         "any threshold, so this is the one lever that cannot "
                         "cost recall. Results go to their own arm.")
    ap.add_argument("--tune", type=int, default=None,
                    help="quick_tune_iterations. COMMON uses 10 against a "
                         "default of 50. Noisy tuning gives a seed-dependent "
                         "hyperparameter set and therefore a seed-dependent "
                         "panel, so this is a second cost-free lever.")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.report:
        for f in sorted(OUT.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            s = d["summary"]
            print(f"\n=== {f.stem} ===")
            print(f"  panels {s['panel_sizes']}  core {s['core_size']}  "
                  f"union {s['union_size']}")
            print(f"  core is {100 * s['core_fraction_of_mean_panel']:.0f}% of the "
                  f"mean panel | mean pairwise Jaccard {s['mean_pairwise_jaccard']} "
                  f"| Kuncheva {s['kuncheva_across_seeds']}")
            if any(s.get("recommended_steps") or []):
                print(f"  recommended step per seed: {s['recommended_steps']}")
            if "last_step" in s:
                l = s["last_step"]
                print(f"  last step instead: panels {l['panel_sizes']}, core "
                      f"{l['core_size']}, union {l['union_size']}, "
                      f"Kuncheva {l['kuncheva_across_seeds']}")
            for b in s.get("step_choice", []):
                print(f"    seed {b['seed']}: band {b['band']} set by "
                      f"{b['band_set_by']}, top {b['top_scoring_step']}, "
                      f"chose {b['chosen']} with {b['n_selected']} features")
            if "ground_truth" in s:
                g = s["ground_truth"]
                print(f"  ground truth: mean per-seed precision {g['mean_precision']}, "
                      f"recall {g['mean_recall']}; core {g['core']}")
        return

    if not args.tier:
        ap.error("--tier is required unless --report is given")

    if args.fixed_split and args.all_data:
        ap.error("--fixed-split and --all-data both decide what selection "
                 "sees; pass one. --all-data already removes the split.")
    arm = ("armC" if args.all_data else
           "armB" if args.fixed_split else "armA")
    extra = {}
    if args.budget is not None:
        extra["parsimony_auc_budget"] = args.budget
        arm += "_budget" + f"{args.budget:g}".replace(".", "")
    if args.holdout:
        extra["enable_holdout_ranking"] = True
        arm += "_holdout"
    # Variance-reduction arms. These change how much averaging happens, not
    # what has to be true for a feature to survive, so they are the arms that
    # can improve reproducibility without trading away recall.
    if args.models is not None:
        extra["n_consensus_models"] = args.models
        arm += f"_m{args.models}"
    if args.tune is not None:
        extra["quick_tune_iterations"] = args.tune
        arm += f"_t{args.tune}"
    work = OUT / f"{args.tier}_{arm}"
    work.mkdir(parents=True, exist_ok=True)
    data_path = work / "data.csv"

    meta = TIERS[args.tier]["build"](data_path)
    print(f"{args.tier}: {meta['n_samples']} samples x {meta['n_features']} features"
          + (f", {len(meta['truth'])} planted" if meta.get("truth") else ""))

    fixed = None
    if args.all_data:
        import SelectOmics as so
        from SelectOmics.data.loaders import load_omics_data
        from SelectOmics.data.preprocessing import prepare_data
        cfg = so.SelectOmicsConfig.standard(str(data_path), meta["target"],
                                            random_seed=0, **COMMON)
        df = load_omics_data(cfg)
        X_raw, y_raw = prepare_data(df, cfg.target_column)
        from sklearn.preprocessing import LabelEncoder
        enc = LabelEncoder().fit(y_raw)
        y_all = enc.transform(y_raw)
        names = [str(c) for c in enc.classes_]
        # An empty test frame rather than None: _adopt_split reads
        # X_test.shape[0] for its log line, and the steps subset X_test
        # alongside X_train. y_test is None, which _adopt_split documents as
        # supported because nothing before the final evaluation reads it.
        fixed = (X_raw, X_raw.iloc[:0], y_all, None, names, enc, len(names))
        print(f"  Arm C: selecting on all {len(X_raw)} rows, nothing held out")
    elif args.fixed_split:
        import SelectOmics as so
        from SelectOmics.data.loaders import load_omics_data
        from SelectOmics.data.preprocessing import (create_train_test_split,
                                                    prepare_data)
        cfg = so.SelectOmicsConfig.standard(str(data_path), meta["target"],
                                            random_seed=0, **COMMON)
        df = load_omics_data(cfg)
        X_raw, y_raw = prepare_data(df, cfg.target_column)
        X_tr, X_te, y_tr, y_te, classes, names, enc, cv = create_train_test_split(
            X_raw, y_raw, cfg)
        fixed = (X_tr, X_te, y_tr, y_te, names, enc, len(classes))
        print(f"  Arm B: one split held fixed, {len(X_tr)} train / {len(X_te)} test")

    # Each seed is written as soon as it finishes, and a seed already on disk is
    # skipped, so a run killed part way costs at most the seed in flight and the
    # tier can be completed one invocation at a time.
    for seed in args.seeds:
        one = work / f"result_{seed}.json"
        if one.exists():
            print(f"  seed {seed} already done, skipping")
            continue
        print(f"  seed {seed} ...", end="", flush=True)
        r = run_seed(data_path, meta["target"], seed, work, fixed, extra)
        one.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f" {r['n_selected']} features"
              + (f", test AUC {r['test_auc']:.4f}" if r["test_auc"] else ""))

    runs = [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(work.glob("result_*.json"),
                            key=lambda f: int(f.stem.split("_")[1]))]
    if not runs:
        sys.exit("no completed seeds to summarise")

    payload = {"tier": args.tier, "arm": arm, "meta": {k: v for k, v in meta.items()
                                                      if k != "truth"},
               "truth": meta.get("truth"), "runs": runs,
               "summary": summarise(runs, meta)}
    dest = OUT / f"{args.tier}_{arm}.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({len(runs)} seeds)")
    s = payload["summary"]
    print(f"core {s['core_size']} of mean panel {s['panel_size_mean']} "
          f"({100 * s['core_fraction_of_mean_panel']:.0f}%), "
          f"union {s['union_size']}, Kuncheva {s['kuncheva_across_seeds']}")


if __name__ == "__main__":
    main()
