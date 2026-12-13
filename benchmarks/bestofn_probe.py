"""
How much does reporting the best of n consensus models inflate a step's AUC?

The n pipelines differ only by seed: same algorithm, same hyperparameters,
same data. They are exchangeable draws, so none of them is genuinely better
than the others, and the largest of their cross-validated AUCs is the luckiest
rather than the best. This measures that luck on real data, by evaluating 25
replicates once and then asking what the max of a random 5, 10 or 25 of them
would have reported against the mean of all 25.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("..").resolve()))
sys.path.insert(0, ".")
import SelectOmics as so
from SelectOmics.data.loaders import load_omics_data
from SelectOmics.data.preprocessing import create_train_test_split, prepare_data
from SelectOmics.models.base import build_consensus_pipeline
from SelectOmics.models.evaluation import evaluate_models_collection
from SelectOmics.models.base import quick_tune_all
from seed_stability import COMMON, TIERS

N_MAX, SEED_STEP, RNG = 25, 100, np.random.default_rng(0)

for tier in ("gbm_mirna", "ov_mirna"):
    d = Path("results_seed_stability") / tier
    d.mkdir(parents=True, exist_ok=True)
    meta = TIERS[tier]["build"](d / "data.csv")
    cfg = so.SelectOmicsConfig.standard(str(d / "data.csv"), meta["target"],
                                        random_seed=1, **COMMON)
    df = load_omics_data(cfg)
    X_raw, y_raw = prepare_data(df, cfg.target_column)
    X_tr, _, y_tr, _, _, _, _, cv = create_train_test_split(X_raw, y_raw, cfg)

    tuned = quick_tune_all(X_tr, y_tr, cfg)
    models = {f"m{i+1}": build_consensus_pipeline(cfg.algorithm,
                                                  1 + i * SEED_STEP, tuned)
              for i in range(N_MAX)}
    ev = evaluate_models_collection(
        pipelines=models, X=X_tr, y=y_tr, cv=cv, n_classes=len(np.unique(y_tr)),
        classes=np.arange(len(np.unique(y_tr))), config=cfg,
        step_name="best-of-n probe", use_bootstrap=True)

    aucs = np.array([r["mean_auc"] for r in ev["results"].values()])
    print(f"\n=== {tier}: {len(aucs)} exchangeable replicates ===")
    print(f"  mean of replicates  {aucs.mean():.4f}")
    print(f"  sd across them      {aucs.std(ddof=1):.4f}")
    print(f"  min to max          {aucs.min():.4f} to {aucs.max():.4f}")
    for n in (5, 10, 25):
        draws = [RNG.choice(aucs, size=n, replace=False).max() for _ in range(4000)]
        infl = float(np.mean(draws)) - aucs.mean()
        print(f"  n={n:2d}: reported {np.mean(draws):.4f}, "
              f"inflation {infl:+.4f} ({infl / aucs.std(ddof=1):.2f} sd)")
