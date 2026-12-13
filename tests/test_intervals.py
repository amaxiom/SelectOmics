"""
Confidence intervals on reported scores.

Every number this package reports as a score now carries a 95% interval, and
the interesting behaviour is at the edges: too few scores to form one, a
resample that loses a class, a metric that is undefined on most replicates. A
wrong interval is worse than none, because a reader cannot tell by looking, so
these check the arithmetic against known answers rather than only checking that
something came back.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from SelectOmics.evaluation.intervals import (
    CI_LEVEL,
    bootstrap_metric_cis,
    format_ci,
    interval_from_scores,
    normal_ci,
    percentile_ci,
    _z_for_level,
)


class TestQuantile:
    @pytest.mark.parametrize("level,expected", [
        (0.95, 1.959964), (0.90, 1.644854), (0.99, 2.575829), (0.80, 1.281552),
    ])
    def test_matches_the_published_normal_quantiles(self, level, expected):
        assert _z_for_level(level) == pytest.approx(expected, abs=1e-5)

    def test_rejects_a_level_outside_the_unit_interval(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                _z_for_level(bad)


class TestNormalInterval:
    def test_centres_on_the_mean(self):
        lo, hi = normal_ci([0.80, 0.82, 0.79, 0.85, 0.81])
        assert (lo + hi) / 2 == pytest.approx(np.mean([0.80, 0.82, 0.79, 0.85, 0.81]))

    def test_width_is_z_times_the_standard_error(self):
        v = [0.80, 0.82, 0.79, 0.85, 0.81]
        se = np.std(v, ddof=1) / np.sqrt(len(v))
        lo, hi = normal_ci(v)
        assert (hi - lo) / 2 == pytest.approx(1.959964 * se, rel=1e-6)

    def test_identical_scores_give_a_zero_width_interval(self):
        lo, hi = normal_ci([0.9] * 5)
        assert lo == pytest.approx(0.9) and hi == pytest.approx(0.9)

    @pytest.mark.parametrize("scores", [[], [0.9], [float("nan")], [float("nan")] * 4])
    def test_too_few_usable_scores_gives_no_interval(self, scores):
        assert normal_ci(scores) == [None, None]

    def test_nan_scores_are_dropped_not_propagated(self):
        clean = normal_ci([0.8, 0.9, 0.7, 0.85])
        dirty = normal_ci([0.8, float("nan"), 0.9, 0.7, float("nan"), 0.85])
        assert dirty == pytest.approx(clean)


class TestPercentileInterval:
    def test_recovers_the_known_percentiles(self):
        lo, hi = percentile_ci(list(range(101)))
        assert lo == pytest.approx(2.5, abs=0.01)
        assert hi == pytest.approx(97.5, abs=0.01)

    @pytest.mark.parametrize("scores", [[], [0.5], [float("nan")]])
    def test_too_few_usable_scores_gives_no_interval(self, scores):
        assert percentile_ci(scores) == [None, None]


class TestSerialisation:
    """Metrics are written with json.dump, which refuses numpy scalars."""

    def test_intervals_are_builtin_floats(self):
        for ci in (normal_ci([0.1, 0.2, 0.3]), percentile_ci([0.1, 0.2, 0.3])):
            for x in ci:
                assert type(x) is float
        json.dumps({"a": normal_ci([0.1, 0.2, 0.3])})

    def test_interval_from_scores_is_serialisable_and_complete(self):
        for method in ("normal", "percentile"):
            d = interval_from_scores([0.1, 0.2, 0.3], method)
            assert set(d) == {"ci_lower", "ci_upper", "ci_level", "ci_method", "ci_n"}
            assert d["ci_level"] == CI_LEVEL
            json.dumps(d)

    def test_every_return_path_carries_the_same_keys(self):
        """A caller reads d['ci_lower'] without checking which branch ran."""
        full = set(interval_from_scores([0.1, 0.2, 0.3], "normal"))
        empty = set(interval_from_scores([], "normal"))
        assert full == empty

    def test_an_unknown_method_is_refused(self):
        with pytest.raises(ValueError):
            interval_from_scores([0.1, 0.2], "wishful")


class TestBootstrapMetricCis:
    @staticmethod
    def _block(values):
        return lambda idx: {"m": float(np.mean(values[idx]))}

    def test_brackets_the_point_estimate(self):
        rng = np.random.default_rng(0)
        vals = rng.normal(0.8, 0.1, size=200)
        out = bootstrap_metric_cis(self._block(vals), ["m"], n_rows=200,
                                   n_bootstrap=500, seed=1)
        lo, hi = out["m"]
        assert lo < float(np.mean(vals)) < hi

    def test_more_rows_give_a_narrower_interval(self):
        rng = np.random.default_rng(0)
        small = rng.normal(0.8, 0.1, size=40)
        large = rng.normal(0.8, 0.1, size=400)
        a = bootstrap_metric_cis(self._block(small), ["m"], 40, 400, seed=1)["m"]
        b = bootstrap_metric_cis(self._block(large), ["m"], 400, 400, seed=1)["m"]
        assert (b[1] - b[0]) < (a[1] - a[0])

    def test_is_reproducible_for_a_fixed_seed(self):
        vals = np.linspace(0, 1, 100)
        kw = dict(n_rows=100, n_bootstrap=200)
        a = bootstrap_metric_cis(self._block(vals), ["m"], seed=7, **kw)
        b = bootstrap_metric_cis(self._block(vals), ["m"], seed=7, **kw)
        assert a == b

    def test_too_few_rows_or_replicates_gives_no_interval(self):
        vals = np.array([0.5])
        assert bootstrap_metric_cis(self._block(vals), ["m"], 1, 500)["m"] == [None, None]
        assert bootstrap_metric_cis(self._block(vals), ["m"], 50, 1)["m"] == [None, None]

    def test_a_metric_that_always_raises_reports_no_interval(self):
        def boom(idx):
            raise RuntimeError("undefined on this resample")
        out = bootstrap_metric_cis(boom, ["m"], n_rows=50, n_bootstrap=100)
        assert out["m"] == [None, None]

    def test_a_metric_undefined_on_most_replicates_reports_no_interval(self):
        """Half-failing is the dangerous case: an interval from the easy draws
        only would be narrow and wrong, so it is withheld instead."""
        state = {"n": 0}

        def flaky(idx):
            state["n"] += 1
            if state["n"] % 4:                 # succeeds on one draw in four
                raise ValueError("no")
            return {"m": 0.5}

        out = bootstrap_metric_cis(flaky, ["m"], n_rows=50, n_bootstrap=100)
        assert out["m"] == [None, None]

    def test_names_never_returned_still_appear(self):
        out = bootstrap_metric_cis(lambda i: {"a": 1.0}, ["a", "b"],
                                   n_rows=10, n_bootstrap=50)
        assert set(out) >= {"a", "b"}
        assert out["b"] == [None, None]


class TestFormatCi:
    def test_renders_the_house_format(self):
        assert format_ci(0.9398, 0.8951, 0.9712) == "0.9398 (95% CI 0.8951 to 0.9712)"

    def test_falls_back_to_the_bare_value_without_an_interval(self):
        assert format_ci(0.9398, None, None) == "0.9398"

    def test_reports_an_undefined_value_as_such(self):
        assert format_ci(None, 0.1, 0.2) == "undefined"
        assert format_ci(float("nan"), 0.1, 0.2) == "undefined"


class TestComprehensiveMetricsCarryIntervals:
    """The end the user sees: every held-out score has an interval, every
    structural output does not, and the whole dict still serialises."""

    @staticmethod
    def _metrics(n_bootstrap=200):
        from SelectOmics.evaluation.metrics import build_comprehensive_metrics
        rng = np.random.default_rng(0)
        n, k = 90, 3
        y = rng.integers(0, k, size=n)
        proba = rng.dirichlet(np.ones(k), size=n)
        # Make the predictions informative so the metrics are not degenerate.
        proba[np.arange(n), y] += 1.5
        proba /= proba.sum(axis=1, keepdims=True)
        pred = proba.argmax(axis=1)
        return build_comprehensive_metrics(
            y_test=y, y_pred=pred, y_proba=proba,
            class_names=["A", "B", "C"], n_classes=k,
            training_result={"mean_auc": 0.9, "std_auc": 0.05},
            step_label="Step 2", algorithm="RF", n_models=5,
            achieved_agreement=0.8, agreement_label="strong",
            original_n_features=100, final_n_features=12,
            ci_n_bootstrap=n_bootstrap,
        )

    @pytest.mark.parametrize("key", [
        "test_auc_macro", "overall_accuracy", "balanced_accuracy",
        "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "A_precision", "B_recall", "C_f1",
    ])
    def test_every_held_out_score_has_an_interval(self, key):
        m = self._metrics()
        assert f"{key}_ci_lower" in m and f"{key}_ci_upper" in m
        lo, hi = m[f"{key}_ci_lower"], m[f"{key}_ci_upper"]
        assert lo is not None and hi is not None
        assert lo <= m[key] <= hi

    @pytest.mark.parametrize("key", [
        "final_features", "original_features", "achieved_agreement",
        "feature_reduction_pct", "A_support",
    ])
    def test_structural_outputs_deliberately_have_none(self, key):
        """These are properties of the run, not estimates of a population
        quantity, so an interval would be a category error."""
        m = self._metrics()
        assert key in m
        assert f"{key}_ci_lower" not in m

    def test_the_generalisation_gap_interval_is_the_right_way_round(self):
        m = self._metrics()
        lo, hi = m["generalization_gap_ci_lower"], m["generalization_gap_ci_upper"]
        assert lo is not None and hi is not None and lo <= hi
        assert lo <= m["generalization_gap"] <= hi

    def test_disabling_the_intervals_leaves_the_estimates_alone(self):
        on, off = self._metrics(200), self._metrics(0)
        assert off["test_auc_macro"] == on["test_auc_macro"]
        assert off["macro_f1"] == on["macro_f1"]
        assert off["test_auc_macro_ci_lower"] is None

    def test_the_whole_payload_still_serialises(self):
        json.dumps(self._metrics())
