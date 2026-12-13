"""
95% confidence intervals for every number this package reports as a score.

Why this module exists
----------------------
A point estimate on n = 130 held-out samples is not a result a reader can act
on, and until this module existed the headline held-out AUC was published
without one. Three different quantities are reported in three different ways,
and each needs its own interval because each has a different source of
uncertainty:

* **Bootstrap validation** already resamples, so its scores ARE a sampling
  distribution and the interval is the 2.5th to 97.5th percentile of them.
* **Cross-validation and the shuffle-split used for leave-one-out** produce one
  score per fold. The interval is a normal approximation, mean +/- z * SE with
  SE = sd / sqrt(folds). This UNDERSTATES the true width, because the folds
  share training data and are therefore not independent, and the module says so
  in `ci_method` rather than hiding it.
* **Held-out test metrics** are computed once on a fixed set of predictions.
  The interval comes from resampling the test ROWS with replacement and
  recomputing the metric. No model is refitted, so the cost is a few seconds
  rather than a retrain, and it measures exactly the thing a reader wants: how
  much the number would move on a different sample of the same size from the
  same population.

What deliberately has no interval
---------------------------------
Panel size, the feature names, the achieved agreement level, the feature
reduction percentage and the step that was chosen. These are not estimates of a
population quantity; they are observed properties of this run. A confidence
interval on "16 features were selected" would be a category error, and inventing
one would make the honest intervals harder to trust.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# One level, used everywhere, so a reader never has to ask which interval a
# number carries.
CI_LEVEL: float = 0.95

# Resamples for a test-set interval. This resamples stored predictions rather
# than refitting, so the cost is milliseconds and there is no reason to be
# stingy; below about 1000 the percentile endpoints themselves get noisy.
DEFAULT_N_BOOTSTRAP: int = 2000

_Z = 1.959963984540054          # two-sided normal quantile at 95%


def _empty_ci() -> List[Optional[float]]:
    """The value every path returns when an interval cannot be computed."""
    return [None, None]


def percentile_ci(scores: Sequence[float],
                  level: float = CI_LEVEL) -> List[Optional[float]]:
    """
    Percentile interval from values that are already a sampling distribution.

    Use for bootstrap replicates. Do not use for cross-validation folds: fold
    scores are not draws from the sampling distribution of the mean, and the
    spread of five of them is not a 95% interval for anything.
    """
    vals = [float(s) for s in scores if s is not None and s == s]
    if len(vals) < 2:
        return _empty_ci()
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(vals, [tail, 100.0 - tail])
    return [float(lo), float(hi)]          # float(): see normal_ci


def normal_ci(scores: Sequence[float],
              level: float = CI_LEVEL) -> List[Optional[float]]:
    """
    Normal-approximation interval for the MEAN of per-fold scores.

    mean +/- z * sd / sqrt(k). Correlated folds make this optimistic; the
    caller records that in `ci_method`.
    """
    vals = [float(s) for s in scores if s is not None and s == s]
    k = len(vals)
    if k < 2:
        return _empty_ci()
    # float() on the way out: numpy scalars do not JSON-serialise, and these
    # land in saved metrics files.
    se = float(np.std(vals, ddof=1)) / float(np.sqrt(k))
    m = float(np.mean(vals))
    z = _z_for_level(level)
    return [float(m - z * se), float(m + z * se)]


def _z_for_level(level: float) -> float:
    """
    Two-sided normal quantile: the z with P(-z < Z < z) = level.

    Bisected on erf rather than pulled from SciPy, because this package does
    not otherwise depend on SciPy and one quantile does not justify adding it.
    """
    if abs(level - CI_LEVEL) < 1e-12:
        return _Z
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    from math import erf, sqrt
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if erf(mid / sqrt(2.0)) < level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def interval_from_scores(scores: Sequence[float],
                         method: str,
                         level: float = CI_LEVEL) -> Dict[str, Any]:
    """
    One interval plus a label saying how it was made and how far to trust it.

    Every return path carries the same keys, so a caller can read
    `['ci_lower']` without checking which branch produced the dict.
    """
    if method == "percentile":
        ci = percentile_ci(scores, level)
        note = "percentile of bootstrap replicates"
    elif method == "normal":
        ci = normal_ci(scores, level)
        note = ("normal approximation over folds; folds share training data, "
                "so this is narrower than the truth")
    else:
        raise ValueError(f"unknown interval method {method!r}")
    return {
        "ci_lower":  ci[0],
        "ci_upper":  ci[1],
        "ci_level":  float(level),
        "ci_method": note,
        "ci_n":      int(len([s for s in scores if s is not None and s == s])),
    }


def bootstrap_metric_cis(
    metric_block: Callable[[np.ndarray], Dict[str, float]],
    metric_names: Sequence[str],
    n_rows: int,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    level: float = CI_LEVEL,
    seed: int = 42,
) -> Dict[str, List[Optional[float]]]:
    """
    Intervals for metrics of a fixed set of predictions, by resampling rows.

    Parameters
    ----------
    metric_block
        f(row_index_array) -> {name: value} for ALL metrics at once. One
        callable rather than one per metric because the expensive part is
        shared: precision, recall and F1 come out of a single
        precision_recall_fscore_support call, and computing them separately
        made this routine five times slower for no benefit.
    metric_names
        Every name `metric_block` may return, so that a metric which fails on
        every replicate still appears in the output with no interval.
    n_rows
        Number of held-out rows.
    n_bootstrap, level, seed
        Replicates, interval level, and the seed that makes this reproducible.

    Returns
    -------
    dict
        name -> [lower, upper], with [None, None] where too few replicates
        produced a finite value. A replicate that misses a class makes a macro
        AUC undefined, which is expected rather than an error, so such
        values are dropped and the remainder are used.
    """
    if n_rows < 2 or n_bootstrap < 2:
        return {name: _empty_ci() for name in metric_names}

    rng = np.random.default_rng(seed)
    collected: Dict[str, List[float]] = {name: [] for name in metric_names}

    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n_rows, size=n_rows)
        try:
            vals = metric_block(idx)
        except Exception:
            # A degenerate resample (one class present, say) is a normal event
            # here, not a bug. Drop the whole replicate.
            continue
        for name, v in vals.items():
            if v is not None and v == v:
                collected.setdefault(name, []).append(float(v))

    out: Dict[str, List[Optional[float]]] = {}
    for name, vals in collected.items():
        # Require a decent share of replicates to have worked before quoting an
        # interval, so a metric that failed on most resamples reports nothing
        # rather than an interval built from the few easy draws.
        out[name] = (percentile_ci(vals, level)
                     if len(vals) >= max(2, int(0.5 * n_bootstrap))
                     else _empty_ci())
        if out[name] == [None, None] and vals:
            logger.debug(
                "No interval for %s: only %d of %d resamples were finite.",
                name, len(vals), n_bootstrap)
    return out


def format_ci(value: Optional[float],
              lower: Optional[float],
              upper: Optional[float],
              digits: int = 4) -> str:
    """'0.9398 (95% CI 0.8951 to 0.9712)', or the bare value when there is no
    interval. Used in logs and tables so the house format is in one place."""
    if value is None or value != value:
        return "undefined"
    body = f"{value:.{digits}f}"
    if lower is None or upper is None or lower != lower or upper != upper:
        return body
    return f"{body} (95% CI {lower:.{digits}f} to {upper:.{digits}f})"
