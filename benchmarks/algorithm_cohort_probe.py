"""Do the per-layer example notebooks' claims hold under the other classifiers?

The ten per-layer notebooks in ``examples/`` all run ``algorithm="XGB"``, and
the user guide draws three qualitative claims from them:

  1. Step 3 usually does not run, skipping in seven of the ten layers because
     Step 2 hands it fewer than ``MIN_FEATURES_FOR_RFECV`` features.
  2. OV Methy is the near-miss, with Step 2 returning 29 against a gate of 30.
  3. Runtime follows Step 3 rather than the feature count.

All three turn on Step 2's output size, which is algorithm-dependent: measured
on synthetic data, the Step 2 intersection ceiling under logistic regression is
2 to 25 features of 2000 where under random forests it is in the hundreds. So
whether Step 3 fires at all may be a property of XGBoost rather than of the
layer, and claim 1 in particular would then be describing the default rather
than the method.

This runs two real microRNA layers under all four algorithms at one seed and
records each step's output size, which is enough to tell whether the claims are
algorithm-robust. It is deliberately NOT a re-run of the notebooks: those carry
published outputs that should not be overwritten, and ten layers times four
algorithms is not affordable.

    python algorithm_cohort_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from seed_stability import COMMON, OUT, TIERS, run_seed  # noqa: E402
from SelectOmics.selection.step3_wrapper import (  # noqa: E402
    MIN_FEATURES_FOR_RFECV as GATE)

TIERS_TO_RUN = ("gbm_mirna", "ov_mirna")
ALGORITHMS = ("XGB", "RF", "LR", "SVM")
SEED = 1

WORK = OUT / "algorithm_cohort_probe"


def one(tier: str, algorithm: str) -> dict:
    work = WORK / f"{tier}_{algorithm.lower()}"
    work.mkdir(parents=True, exist_ok=True)
    data_path = work / "data.csv"
    meta = TIERS[tier]["build"](data_path)

    t0 = time.perf_counter()
    r = run_seed(data_path, meta["target"], SEED, work,
                 extra={"algorithm": algorithm})
    r["wall_seconds"] = round(time.perf_counter() - t0, 1)
    r["algorithm"] = algorithm
    r["tier"] = tier
    return r


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    out = {}
    for tier in TIERS_TO_RUN:
        for algorithm in ALGORITHMS:
            key = f"{tier}_{algorithm.lower()}"
            print(f"running {key} seed {SEED} ...", flush=True)
            try:
                out[key] = one(tier, algorithm)
            except Exception as exc:                      # noqa: BLE001
                # A classifier that cannot complete a layer is itself a
                # finding, so it is recorded rather than aborting the matrix.
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                out[key] = {"tier": tier, "algorithm": algorithm,
                            "error": f"{type(exc).__name__}: {exc}"}
                continue
            s = out[key].get("steps") or {}
            print(f"  step1 {(s.get('step1') or {}).get('n_features_out')}  "
                  f"step2 {(s.get('step2') or {}).get('n_features_out')}  "
                  f"step3 {(s.get('step3') or {}).get('n_features_out')}  "
                  f"panel {out[key].get('n_selected')}  "
                  f"{out[key].get('wall_seconds')}s", flush=True)

    (WORK / "cohort_probe.json").write_text(json.dumps(out, indent=2),
                                            encoding="utf-8")

    print()
    print("=" * 92)
    print(f"Per-step output size on two real microRNA layers, seed {SEED}, "
          f"Step 3 gate = {GATE}")
    print("=" * 92)
    hdr = (f"  {'layer':12s} {'algo':5s} {'step1':>7s} {'step2':>7s} "
           f"{'step3':>7s} {'panel':>7s} {'step3 fired':>12s} {'wall s':>8s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for key, r in out.items():
        if r.get("error"):
            print(f"  {r['tier']:12s} {r['algorithm']:5s} "
                  f"{'FAILED: ' + r['error'][:52]}")
            continue
        s = r.get("steps") or {}
        s2 = (s.get("step2") or {}).get("n_features_out")
        s3 = (s.get("step3") or {}).get("n_features_out")
        # Read what the step reported rather than re-deriving the gate here:
        # a step that did not decide the panel says so in consensus_outcome,
        # and inferring it from the feature count would duplicate the rule
        # this probe is supposed to be testing.
        outcome = (s.get("step3") or {}).get("consensus_outcome")
        if outcome in (None, "skipped", "disabled"):
            fired = outcome or "not recorded"
        else:
            fired = "yes"
        print(f"  {r['tier']:12s} {r['algorithm']:5s} "
              f"{str((s.get('step1') or {}).get('n_features_out')):>7s} "
              f"{str(s2):>7s} {str(s3):>7s} "
              f"{str(r.get('n_selected')):>7s} {fired:>12s} "
              f"{str(r.get('wall_seconds')):>8s}")
    print()
    print("  Read the step2 column against the gate of 30. If Step 2 clears it")
    print("  under some algorithms and not others on the SAME layer, then")
    print("  'Step 3 usually does not run' is a statement about XGBoost and")
    print("  the user guide should say so.")


if __name__ == "__main__":
    main()
