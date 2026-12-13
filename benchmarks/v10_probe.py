"""Score V10 of PREREGISTRATION_VARIANCE_REDUCTION.md, which was registered
against a table the arm it names does not produce.

V10: on any seed whose delivered panel is longer at ``armC_m25`` than at
``armC``, Step 2's output is between 29 and 31 features inclusive. The
hypothesis behind it is the Step 3 entry gate: ``MIN_FEATURES_FOR_RFECV`` is
30 and Step 3 skips outright below it, so a Step 2 output of 29 is passed
through whole while 30 is narrowed. That would make a STRICTER Step 2 deliver
a LONGER panel, which is the non-monotonicity section 10.9 recorded.

Why it could not be scored
--------------------------
The prediction reads Step 2's output off the per-step validation table, and
Arm C produces none: it runs selection only, with no held-out evaluation, so
``validation_by_step`` is empty for every seed of every Arm C run already on
disk. ``seed_stability.run_seed`` now records per-step output sizes directly,
which is the actual fix, but the published runs predate it.

What this probe does
--------------------
Only one seed is needed. Across both cohorts and both model counts, the
antecedent fires on OV microRNA at seeds 1 and 2 for ``armC_m10`` and at seed
5 for ``armC_m25``; V10 as written names ``armC_m25``, so seed 5 is the case.
This re-runs that one cell and reads Step 2's output off the step results.

It writes to its own directory rather than into the published arm. The runs on
disk predate the ``relax_consensus_intersection`` floor change, and although
that change is a no-op wherever the agreement brake binds first, a re-run is
not guaranteed byte-identical to a pre-fix one and should not quietly replace
evidence the published figures were computed from.

    python v10_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from seed_stability import COMMON, OUT, TIERS, run_seed  # noqa: E402

TIER = "ov_mirna"
SEED = 5
GATE_LOW, GATE_HIGH = 29, 31

WORK = OUT / "v10_probe"


def one(models: int) -> dict:
    """One Arm C run at the given consensus model count."""
    import SelectOmics as so
    from SelectOmics.data.loaders import load_omics_data
    from SelectOmics.data.preprocessing import prepare_data
    from sklearn.preprocessing import LabelEncoder

    work = WORK / f"m{models}"
    work.mkdir(parents=True, exist_ok=True)
    data_path = work / "data.csv"
    meta = TIERS[TIER]["build"](data_path)

    # Arm C exactly as seed_stability builds it: every row selects, an empty
    # test frame, and the split installed through _adopt_split.
    cfg = so.SelectOmicsConfig.standard(str(data_path), meta["target"],
                                        random_seed=0, **COMMON)
    df = load_omics_data(cfg)
    X_raw, y_raw = prepare_data(df, cfg.target_column)
    enc = LabelEncoder().fit(y_raw)
    y_all = enc.transform(y_raw)
    names = [str(c) for c in enc.classes_]
    fixed = (X_raw, X_raw.iloc[:0], y_all, None, names, enc, len(names))

    print(f"  running {TIER} armC_m{models} seed {SEED} "
          f"({len(X_raw)} rows, nothing held out) ...", flush=True)
    return run_seed(data_path, meta["target"], SEED, work,
                    fixed_split=fixed, extra={"n_consensus_models": models})


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    out = {}
    for models in (5, 25):
        r = one(models)
        out[f"m{models}"] = r
        s2 = (r.get("steps") or {}).get("step2") or {}
        s3 = (r.get("steps") or {}).get("step3") or {}
        print(f"    panel {r['n_selected']}  "
              f"step2 out {s2.get('n_features_out')}  "
              f"step3 out {s3.get('n_features_out')} "
              f"({s3.get('consensus_outcome')})")

    (WORK / "v10.json").write_text(json.dumps(out, indent=2),
                                   encoding="utf-8")

    base, m25 = out["m5"], out["m25"]
    s2 = ((m25.get("steps") or {}).get("step2") or {}).get("n_features_out")
    print()
    print("=" * 72)
    print(f"V10, {TIER} seed {SEED}")
    print(f"  panel at armC     {base['n_selected']}")
    print(f"  panel at armC_m25 {m25['n_selected']}")
    if m25["n_selected"] <= base["n_selected"]:
        print("  the antecedent does not fire on this re-run: the panel did "
              "not lengthen, so V10 has no case to answer here. The published "
              "runs had 10 and 12; a re-run differing means the arm is not "
              "reproducible seed for seed, which is its own finding.")
        return
    print(f"  Step 2 output     {s2}")
    if s2 is None:
        print("  STILL NOT SCORABLE: Step 2 recorded no output size.")
    elif GATE_LOW <= s2 <= GATE_HIGH:
        print(f"  V10 HOLDS: Step 2 landed in [{GATE_LOW}, {GATE_HIGH}], so "
              f"the Step 3 gate is the mechanism, as registered.")
    else:
        print(f"  V10 FAILS: Step 2 returned {s2}, outside "
              f"[{GATE_LOW}, {GATE_HIGH}], so a second mechanism couples a "
              f"tighter Step 2 to a longer panel and section 6's explanation "
              f"was incomplete.")


if __name__ == "__main__":
    main()
