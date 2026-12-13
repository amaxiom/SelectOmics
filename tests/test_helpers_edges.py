"""
Helper edge cases and environment probes.

These functions sit under everything else: the AUC helper every fold calls, the
label attached to a consensus level, and the hardware probes that decide
whether a run uses a GPU or how many cores it claims. They are written to
degrade rather than raise, because a failure here would abort a run over
something incidental, so each test drives a failure and checks the degraded
value.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import pytest

from SelectOmics.utils.helpers import (
    agreement_label,
    compute_macro_auc_ovr,
    detect_cpu_count,
    detect_gpu,
    ensure_binary_proba,
    print_adequacy_warning,
    relax_consensus_intersection,
    _warn_step_adequacy,
)


# ---------------------------------------------------------------------------
# compute_macro_auc_ovr
# ---------------------------------------------------------------------------

class TestMacroAucOvr:

    def test_a_dataframe_of_probabilities_is_accepted(self):
        """Some sklearn versions hand back a DataFrame rather than an array."""
        rng = np.random.RandomState(0)
        y = np.array([0, 1] * 20)
        proba = pd.DataFrame(rng.rand(40, 2), columns=["a", "b"])
        auc = compute_macro_auc_ovr(y, proba, classes=np.array([0, 1]))
        assert 0.0 <= auc <= 1.0

    def test_a_single_class_falls_back_to_chance(self):
        """
        With one class present no per-class slice has two labels, so nothing is
        scorable. 0.5 records "no information", which is what a caller
        averaging over folds needs.
        """
        y = np.zeros(20, dtype=int)
        proba = np.column_stack([np.ones(20) * 0.6, np.ones(20) * 0.4])
        assert compute_macro_auc_ovr(y, proba, classes=np.array([0, 1])) == 0.5

    def test_an_unscorable_class_is_skipped_not_fatal(self):
        """
        A probability column that makes roc_auc_score raise must cost that one
        class, not the whole score.
        """
        y = np.array([0, 1, 2] * 10)
        proba = np.full((30, 3), np.nan)
        proba[:, 0] = np.linspace(0, 1, 30)
        auc = compute_macro_auc_ovr(y, proba, classes=np.array([0, 1, 2]))
        assert 0.0 <= auc <= 1.0

    def test_a_scorable_multiclass_case_beats_chance(self):
        y = np.array([0, 1, 2] * 10)
        proba = np.zeros((30, 3))
        proba[np.arange(30), y] = 1.0
        auc = compute_macro_auc_ovr(y, proba, classes=np.array([0, 1, 2]))
        assert auc == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# ensure_binary_proba
# ---------------------------------------------------------------------------

class TestEnsureBinaryProba:

    def test_a_one_dimensional_score_becomes_two_columns(self):
        out = ensure_binary_proba(np.linspace(0, 1, 10), n_classes=2)
        assert out.shape == (10, 2)
        assert np.allclose(out.sum(axis=1), 1.0)

    def test_an_already_two_column_matrix_is_left_alone(self):
        proba = np.column_stack([np.linspace(1, 0, 10), np.linspace(0, 1, 10)])
        out = ensure_binary_proba(proba, n_classes=2)
        assert out.shape == (10, 2)


# ---------------------------------------------------------------------------
# agreement_label
# ---------------------------------------------------------------------------

class TestAgreementLabel:

    @pytest.mark.parametrize("agreement,expected", [
        (1.00, "unanimous"),
        (0.85, "strong"),
        (0.65, "moderate"),
        (0.45, "weak"),
        (0.10, "minimal"),
        (0.00, "minimal"),
    ])
    def test_each_band(self, agreement, expected):
        assert agreement_label(agreement) == expected

    def test_a_ranked_outcome_says_it_was_not_agreed(self):
        """
        A ranked panel carries no agreement at all. Labelling it with a band
        would overstate what the run established.
        """
        assert agreement_label(0.0, how="rank_average") == \
            "none (ranked, not agreed)"
        assert agreement_label(1.0, how="rank_average") == \
            "none (ranked, not agreed)"

    def test_a_negative_agreement_still_lands_in_a_band(self):
        """Defensive: the loop must not fall through to an undefined label."""
        assert agreement_label(-0.5) == "minimal"


# ---------------------------------------------------------------------------
# relax_consensus_intersection: the ceiling rung
# ---------------------------------------------------------------------------

class TestConsensusCeiling:
    """
    The second argument is n_models, not n_features. Each vote array holds a
    per-feature COUNT of how many of the n_models replicates voted for it
    within one stage, and a feature survives only where every stage agrees.
    """

    def test_unanimity_is_reported_as_consensus(self):
        """Landing on the first rung means the panel held at full agreement."""
        votes = [np.array([2, 2, 2, 0, 0]), np.array([2, 2, 2, 0, 0])]
        res = relax_consensus_intersection(votes, n_models=2, min_features=3)
        assert res.mask.sum() == 3
        assert res.how == "consensus"
        assert res.votes_required == 2

    def test_falling_short_at_unanimity_relaxes_one_vote(self):
        """
        Only two features are unanimous, so a floor of three forces the search
        down a rung, and that has to be reported as relaxed rather than passed
        off as full agreement.
        """
        votes = [np.array([2, 2, 1, 1, 0]), np.array([2, 2, 2, 1, 0])]
        res = relax_consensus_intersection(votes, n_models=2, min_features=3)
        assert res.how == "relaxed"
        assert res.votes_required < 2
        assert res.mask.sum() >= 3

    def test_a_floor_above_the_ceiling_cannot_invent_features(self):
        """
        Nothing can be selected that some stage gave no vote at all. A floor
        above that one-vote ceiling is unmeetable, and the result is capped
        there rather than padded.
        """
        votes = [np.array([2, 2, 0, 0, 0, 0, 0, 0, 0, 0]),
                 np.array([2, 1, 0, 0, 0, 0, 0, 0, 0, 0])]
        res = relax_consensus_intersection(votes, n_models=2, min_features=9)
        assert res.mask.sum() <= 2, (
            "selected a feature that a stage never voted for"
        )

    def test_the_union_rung_can_exceed_the_intersection_ceiling(self):
        """
        allow_union replaces the intersection ceiling with the union one, so it
        can only ever return at least as much as the intersection did.
        """
        votes = [np.array([2, 2, 0, 0, 0]), np.array([0, 0, 2, 2, 0])]
        tight = relax_consensus_intersection(votes, n_models=2, min_features=4)
        loose = relax_consensus_intersection(votes, n_models=2, min_features=4,
                                             allow_union=True)
        assert loose.mask.sum() >= tight.mask.sum()


# ---------------------------------------------------------------------------
# Hardware probes
# ---------------------------------------------------------------------------

class TestHardwareProbes:

    def test_gpu_detection_answers_rather_than_raising(self):
        """
        Runs on machines with no CUDA, an old xgboost, or no xgboost at all.
        Any of those must be a False, not an exception.
        """
        assert detect_gpu() in (True, False)

    def test_cpu_count_is_at_least_one(self):
        assert detect_cpu_count() >= 1

    def test_cpu_count_falls_back_when_the_modern_api_is_absent(self,
                                                                monkeypatch):
        """
        os.process_cpu_count arrived in 3.13. On older interpreters the
        affinity mask is consulted instead, and that path is unreachable here
        without removing the newer function.
        """
        monkeypatch.delattr(os, "process_cpu_count", raising=False)
        assert detect_cpu_count() >= 1

    def test_cpu_count_degrades_to_one_when_the_environment_refuses(
        self, monkeypatch
    ):
        """
        Some restricted containers will not report a core count. Running
        serially beats failing to start.
        """
        def boom():
            raise OSError("no core count available")

        monkeypatch.setattr(os, "process_cpu_count", boom, raising=False)
        monkeypatch.setattr(os, "cpu_count", boom)
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
        assert detect_cpu_count() == 1


# ---------------------------------------------------------------------------
# Sample-size adequacy warnings
# ---------------------------------------------------------------------------

class TestAdequacyWarnings:

    def test_severe_underdetermination_is_reported(self, caplog):
        caplog.set_level(logging.WARNING, logger="SelectOmics")
        adequacy = {"n_samples": 20, "per_class_flag": "critical",
                    "overall_severity": "critical", "warnings": []}
        print_adequacy_warning("Step 1", n_features_current=5000,
                               adequacy=adequacy)
        assert "n/p" in caplog.text

    def test_the_high_dimensional_band_is_distinct(self, caplog):
        caplog.set_level(logging.WARNING, logger="SelectOmics")
        adequacy = {"n_samples": 80, "per_class_flag": "adequate",
                    "overall_severity": "moderate", "warnings": []}
        print_adequacy_warning("Step 2", n_features_current=120,
                               adequacy=adequacy)
        assert "high-dimensional" in caplog.text

    def test_no_adequacy_information_is_not_an_error(self):
        print_adequacy_warning("Step 1", 100, None)

    def test_the_deprecated_alias_still_forwards(self, caplog):
        caplog.set_level(logging.WARNING, logger="SelectOmics")
        adequacy = {"n_samples": 20, "per_class_flag": "critical",
                    "overall_severity": "critical", "warnings": []}
        _warn_step_adequacy("Step 1", 5000, adequacy, verbose=True)
        assert caplog.text.strip()

    def test_the_deprecated_alias_stays_silent_when_not_verbose(self, caplog):
        caplog.set_level(logging.WARNING, logger="SelectOmics")
        adequacy = {"n_samples": 20, "per_class_flag": "critical",
                    "overall_severity": "critical", "warnings": []}
        _warn_step_adequacy("Step 1", 5000, adequacy, verbose=False)
        assert caplog.text.strip() == ""


# ---------------------------------------------------------------------------
# enable_logging
# ---------------------------------------------------------------------------

class TestEnableLogging:
    """
    Public API that mutates the package logger. The conftest fixture restores
    it after each test, so these can configure it freely.
    """

    def test_a_new_handler_type_is_attached(self):
        import logging
        import SelectOmics

        pkg = logging.getLogger("SelectOmics")
        before = len(pkg.handlers)
        SelectOmics.enable_logging(logging.INFO,
                                   handler=logging.FileHandler(
                                       __import__("tempfile").mkstemp()[1]))
        assert len(pkg.handlers) > before, "the handler was never attached"

    def test_repeating_a_call_updates_rather_than_stacking(self):
        """
        Calling twice must not attach a second handler of the same type, or
        every message would be emitted twice per call.
        """
        import logging
        import SelectOmics

        pkg = logging.getLogger("SelectOmics")
        SelectOmics.enable_logging("WARNING")
        after_first = len(pkg.handlers)
        SelectOmics.enable_logging("DEBUG")
        assert len(pkg.handlers) == after_first, "a duplicate handler stacked"

    def test_the_level_actually_changes_on_a_repeat_call(self):
        """
        The second call has to update the existing handler's level too, or
        enable_logging('DEBUG') after enable_logging('WARNING') would raise the
        logger level while the handler kept filtering the messages out.
        """
        import logging
        import SelectOmics

        SelectOmics.enable_logging("WARNING")
        SelectOmics.enable_logging("DEBUG")
        pkg = logging.getLogger("SelectOmics")
        assert pkg.level == logging.DEBUG
        # The package attaches a NullHandler at import whose level is NOTSET,
        # so only the handler enable_logging manages is checked here.
        managed = [h for h in pkg.handlers
                   if not isinstance(h, logging.NullHandler)]
        assert managed, "enable_logging attached no handler"
        assert all(h.level == logging.DEBUG for h in managed), (
            "the logger level was raised but its handler kept filtering at the "
            "old level, so the extra messages would never be emitted"
        )


# ---------------------------------------------------------------------------
# relax_consensus_intersection: the floor is a target, not a lower bound
# ---------------------------------------------------------------------------

def _votes(counts, n_features):
    """Two identical stage arrays with the given per-feature vote counts.

    Identical stages make the intersection equal to a single stage, which is
    what makes the rung sizes in these tests easy to read off.
    """
    v = np.zeros(n_features, dtype=int)
    v[:len(counts)] = counts
    return [v, v]


class TestFloorIsATarget:
    """
    Rung sizes are whatever the votes produce, so a feature floor often falls
    in a GAP between two of them. Stopping at the first rung to clear the
    floor then overshoots by however wide that gap is, and the overshoot is
    all false positives: measured on a synthetic scenario with 10 informative
    features among 2000, a floor of 15 landed on a rung of 57 at precision
    0.260 where the rung above it held 12 at precision 0.799.
    """

    def test_a_gross_overshoot_is_declined_for_the_nearer_rung(self):
        """12 features three short of the floor beat 52 features 37 over it."""
        # 12 features at 2 votes, 40 more at 1: rungs are 0, 0, 0, 12, 52.
        res = relax_consensus_intersection(
            _votes([2] * 12 + [1] * 40, 200), n_models=5, min_features=15)
        assert res.mask.sum() == 12, (
            "took the rung 37 features over the floor instead of the one 3 "
            "features under it"
        )
        assert res.votes_required == 2
        assert res.how == "floor_nearest", (
            "a panel deliberately smaller than the floor must say so, not be "
            "reported as an ordinary relaxation"
        )

    def test_a_tie_goes_to_the_rung_that_meets_the_floor(self):
        """Equal distance is not a reason to go under a documented minimum."""
        # 8 features at 2 votes, 4 more at 1: rungs are 0, 0, 0, 8, 12.
        # A floor of 10 is 2 above the first and 2 below the second.
        res = relax_consensus_intersection(
            _votes([2] * 8 + [1] * 4, 100), n_models=5, min_features=10)
        assert res.mask.sum() == 12
        assert res.how == "relaxed"

    def test_a_rung_under_half_the_floor_is_a_different_request(self):
        """
        The nearest rung is not taken at any cost. Without a bound on the
        shortfall the same reasoning would hand back 3 features to a caller
        who asked for 20, because 3 is nearer 20 than 100 is.
        """
        # 3 features at 2 votes, 97 more at 1: rungs are 0, 0, 0, 3, 100.
        res = relax_consensus_intersection(
            _votes([2] * 3 + [1] * 97, 300), n_models=5, min_features=20)
        assert res.mask.sum() == 100, (
            "returned less than a sixth of the requested floor to avoid an "
            "overshoot"
        )
        assert res.how == "relaxed"

    def test_unanimity_clearing_the_floor_is_untouched(self):
        """
        The wide real-data layers land on the first rung, where there is no
        stricter rung to prefer, so this change cannot reach them. Measured on
        GBM and OV microRNA it moves nothing on any of ten runs.
        """
        res = relax_consensus_intersection(
            _votes([5] * 120 + [3] * 30, 286), n_models=5, min_features=15)
        assert res.mask.sum() == 120
        assert res.votes_required == 5
        assert res.how == "consensus"

    @pytest.mark.parametrize("floor", [4, 8, 15, 20, 40])
    def test_the_shortfall_is_never_worse_than_half(self, floor):
        """
        The one guarantee the change weakens is "never fewer than the floor".
        What replaces it has to hold for every shape, so it is checked over a
        spread of floors against a ladder with a wide gap in it.
        """
        res = relax_consensus_intersection(
            _votes([4] * 3 + [2] * 11 + [1] * 60, 300),
            n_models=5, min_features=floor)
        if res.how == "floor_nearest":
            assert res.mask.sum() >= floor / 2, (
                f"returned {res.mask.sum()} features against a floor of "
                f"{floor}, more than half short"
            )

    def test_min_consensus_still_wins_when_both_bind(self):
        """
        The agreement brake is the stronger claim and is unaffected: it stops
        the descent before the floor is reached, and that outcome keeps its
        own name rather than being relabelled as a nearest-rung landing.
        """
        res = relax_consensus_intersection(
            _votes([5] * 2 + [1] * 60, 200), n_models=5,
            min_features=15, min_consensus=1.0)
        assert res.votes_required == 5
        assert res.mask.sum() == 2
        assert res.how == "consensus_limited"


class TestUnionRungDoesNotClaimCrossStageAgreement:
    """A union rung needs its votes in ONE stage, so its fraction is not
    agreement between the stages and must not be read off the same bands.

    Found while verifying the consensus results under logistic regression and
    support vector machines. Under both, one stage selects so broadly that it
    votes unanimously for everything it was given, which makes the union
    ladder flat: the same 582 of 2000 features at every rung from unanimity
    down to one vote. The panel was being reported as 'unanimous' at an
    agreement of 1.00 while the intersection on the same data returned 3
    features.

    The arrays below reproduce that shape. One stage keeps 3 features at
    unanimity and 17 more at a single vote; the other keeps 400 unanimously.
    The union ladder is then satisfied at unanimity by the broad stage on its
    own. The union rung is reachable at all only because ``min_consensus``
    stops the descent at 2 of 5 before the feature floor is met, which is how
    it is reached in practice too: without a brake the intersection always
    reaches its own ceiling at one vote, and the ceiling can never be below
    the floor it caps.
    """

    @staticmethod
    def _stages(required=5):
        # _votes returns a PAIR of identical stage arrays; these two stages
        # differ from each other, so one array is taken from each.
        narrow = _votes([required] * 3 + [1] * 17, 2000)[0]
        broad = _votes([required] * 400, 2000)[0]
        return [narrow, broad]

    def test_a_union_rung_is_not_called_unanimous(self):
        res = relax_consensus_intersection(
            self._stages(), n_models=5, min_features=15,
            min_consensus=0.4, allow_union=True)
        assert res.how == "union"
        assert res.mask.sum() == 400
        assert res.agreement == pytest.approx(1.0)
        assert res.label == "within one stage only"
        assert "unanimous" not in res.label

    def test_the_intersection_on_the_same_data_is_unaffected(self):
        res = relax_consensus_intersection(
            self._stages(), n_models=5, min_features=15,
            min_consensus=0.4, allow_union=False)
        assert res.how == "consensus_limited"
        assert res.mask.sum() == 3, "the intersection requires BOTH stages"

    def test_an_ordinary_consensus_still_reads_off_the_bands(self):
        res = relax_consensus_intersection(
            _votes([5] * 20, 2000), n_models=5, min_features=15,
            min_consensus=None, allow_union=True)
        assert res.how == "consensus"
        assert res.label == "unanimous"

    @pytest.mark.parametrize("required", [5, 4, 3, 2])
    def test_no_union_rung_borrows_a_band_at_any_level(self, required):
        res = relax_consensus_intersection(
            self._stages(required), n_models=5, min_features=15,
            min_consensus=0.4, allow_union=True)
        assert res.how == "union"
        assert res.votes_required == required
        assert res.label == "within one stage only"
