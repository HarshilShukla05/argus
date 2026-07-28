"""Tests for argus.eval.metrics.

Every expected value here is either hand-computed or forced by a construction
whose answer is obvious. There are no golden files and no self-consistency
assertions (`f(x) == f(x)`), because those pass just as happily against a
broken implementation.

The nasty cases get the most attention: all-one-class input, ties, censored
events, empty input. Those are exactly where a metric library quietly returns
0.0 and makes a broken detector look shippable.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from argus.eval import metrics as M


# ==========================================================================
# binary_clf_curve / ties
# ==========================================================================
def test_curve_starts_at_predict_nothing():
    fps, tps, thr = M.binary_clf_curve([0, 1], [0.1, 0.9])
    assert (fps[0], tps[0]) == (0, 0)
    assert thr[0] == np.inf


def test_curve_collapses_ties_into_one_threshold():
    # Four samples, two distinct scores -> 2 realisable thresholds (+ the
    # predict-nothing point). A tie cannot be split by any threshold.
    fps, tps, thr = M.binary_clf_curve([1, 0, 1, 0], [0.5, 0.5, 0.2, 0.2])
    assert len(thr) == 3
    assert thr.tolist() == [np.inf, 0.5, 0.2]
    assert tps.tolist() == [0, 1, 2]
    assert fps.tolist() == [0, 1, 2]


def test_curve_is_stable_under_input_permutation():
    y = [1, 0, 1, 0, 1, 1]
    s = [0.9, 0.9, 0.4, 0.1, 0.4, 0.05]
    a = M.binary_clf_curve(y, s)
    order = [3, 0, 5, 1, 4, 2]
    b = M.binary_clf_curve([y[i] for i in order], [s[i] for i in order])
    for x, z in zip(a, b, strict=True):
        assert np.array_equal(x, z)


def test_empty_input_gives_the_degenerate_curve_not_a_crash():
    fps, tps, thr = M.binary_clf_curve([], [])
    assert fps.tolist() == [0] and tps.tolist() == [0] and thr.tolist() == [np.inf]


@pytest.mark.parametrize(
    "y, s, msg",
    [
        ([1, 0], [0.5], "length mismatch"),
        ([2, 0], [0.5, 0.1], "binary"),
        ([1, 0], [np.nan, 0.1], "NaN"),
        ([[1, 0]], [[0.5, 0.1]], "1-D"),
    ],
)
def test_bad_input_raises_rather_than_guessing(y, s, msg):
    with pytest.raises(ValueError, match=msg):
        M.binary_clf_curve(y, s)


# ==========================================================================
# AUC / AP
# ==========================================================================
def test_roc_auc_perfect_and_inverted():
    y = [0, 0, 1, 1]
    assert M.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_roc_auc_all_tied_is_exactly_half():
    # A model that outputs a constant has zero ranking information. If ties
    # were broken by input order this would come out 1.0 or 0.0.
    assert M.roc_auc([1, 1, 0, 0], [0.7, 0.7, 0.7, 0.7]) == 0.5


def test_roc_auc_hand_computed():
    # scores desc: 0.9(P) 0.6(N) 0.4(P) 0.1(N). Positives=2, negatives=2.
    # Pairs (pos, neg) where pos ranks higher: (0.9,0.6),(0.9,0.1),(0.4,0.1) = 3/4.
    assert M.roc_auc([1, 0, 1, 0], [0.9, 0.6, 0.4, 0.1]) == pytest.approx(0.75)


def test_roc_auc_undefined_with_one_class():
    # NOT 0.5, NOT 0.0 -- an AUC without both classes does not exist, and
    # returning a number here is how a single-class eval slice gets a passing
    # grade by accident.
    assert math.isnan(M.roc_auc([1, 1, 1], [0.1, 0.5, 0.9]))
    assert math.isnan(M.roc_auc([0, 0, 0], [0.1, 0.5, 0.9]))
    assert math.isnan(M.roc_auc([], []))


def test_average_precision_hand_computed():
    # ranked: P N P. AP = 1/2 * (1/1) + 1/2 * (2/3) = 0.5 + 0.3333 = 0.83333
    assert M.average_precision([1, 0, 1], [0.9, 0.5, 0.1]) == pytest.approx(0.8333333, abs=1e-6)


def test_average_precision_perfect_is_one():
    assert M.average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)


def test_average_precision_undefined_without_positives():
    assert math.isnan(M.average_precision([0, 0, 0], [0.1, 0.2, 0.3]))


def test_pr_curve_predict_nothing_precision_is_undefined_not_one():
    precision, recall, thr = M.pr_curve([1, 0], [0.9, 0.1])
    assert thr[0] == np.inf
    assert math.isnan(precision[0])
    assert recall[0] == 0.0


def test_auc_of_hand_drawn_curve():
    assert M.auc([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.5)
    assert M.auc([0.0, 0.5, 1.0], [0.0, 1.0, 1.0]) == pytest.approx(0.75)
    assert math.isnan(M.auc([0.0], [1.0]))


# ==========================================================================
# recall_at_fpr / fpr_at_recall
# ==========================================================================
def test_recall_at_fpr_hand_computed():
    # 10 negatives scoring 0.0..0.9 in 0.1 steps is not needed; keep it small.
    # negatives at 0.10, 0.20, 0.30, 0.40 ; positives at 0.15, 0.35, 0.90, 0.95
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    s = [0.10, 0.20, 0.30, 0.40, 0.15, 0.35, 0.90, 0.95]
    # max_fpr=0.25 allows at most 1 of 4 negatives. Threshold 0.35 admits
    # scores >= 0.35: {0.40(N), 0.35(P), 0.90(P), 0.95(P)} -> fp=1, tp=3.
    op = M.recall_at_fpr(y, s, 0.25)
    assert op.fpr == pytest.approx(0.25)
    assert op.recall == pytest.approx(0.75)
    assert op.threshold == pytest.approx(0.35)
    assert (op.tp, op.fp, op.fn, op.tn) == (3, 1, 1, 3)


def test_recall_at_fpr_zero_allows_no_false_positives():
    y = [0, 0, 1, 1]
    s = [0.1, 0.6, 0.5, 0.9]
    op = M.recall_at_fpr(y, s, 0.0)
    assert op.fpr == 0.0
    # Only the 0.9 positive clears the top negative at 0.6.
    assert op.recall == pytest.approx(0.5)
    assert op.threshold == pytest.approx(0.9)


def test_recall_at_fpr_never_exceeds_the_budget_and_never_interpolates():
    rng = np.random.default_rng(7)
    y = np.r_[np.zeros(37, int), np.ones(23, int)]
    s = np.r_[rng.normal(0, 1, 37), rng.normal(1, 1, 23)]
    for max_fpr in (0.0, 0.01, 0.03, 0.05, 0.1, 0.5, 1.0):
        op = M.recall_at_fpr(y, s, max_fpr)
        assert op.fpr <= max_fpr + 1e-12
        # The achieved point is realisable: it is exactly k/37 for some k.
        assert op.fp == pytest.approx(op.fpr * 37)
        # And it is realisable by an actual threshold on the data.
        assert op.tp == int(np.sum(s[y == 1] >= op.threshold))


def test_recall_at_fpr_ties_are_all_or_nothing():
    # The two 0.5 samples (one P one N) cannot be separated. With no FPR budget
    # neither can be admitted, so recall is 1/2 not 1.0.
    y = [1, 1, 0]
    s = [0.9, 0.5, 0.5]
    op = M.recall_at_fpr(y, s, 0.0)
    assert op.recall == pytest.approx(0.5)
    assert op.fp == 0


def test_recall_at_fpr_without_negatives_is_infeasible_not_perfect():
    op = M.recall_at_fpr([1, 1, 1], [0.1, 0.5, 0.9], 0.03)
    assert op.feasible is False
    assert math.isnan(op.fpr)
    assert "no negatives" in op.note


def test_recall_at_fpr_without_positives_reports_nan_recall():
    op = M.recall_at_fpr([0, 0, 0], [0.1, 0.5, 0.9], 0.5)
    assert math.isnan(op.recall)
    assert op.fpr <= 0.5


def test_recall_at_fpr_on_empty_input():
    op = M.recall_at_fpr([], [], 0.03)
    assert op.feasible is False
    assert (op.tp, op.fp) == (0, 0)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_recall_at_fpr_rejects_nonsense_budgets(bad):
    with pytest.raises(ValueError):
        M.recall_at_fpr([0, 1], [0.1, 0.9], bad)


def test_fpr_at_recall_hand_computed():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    s = [0.10, 0.20, 0.30, 0.40, 0.15, 0.35, 0.90, 0.95]
    # recall >= 0.75 needs the positives at 0.35, 0.90, 0.95 -> threshold 0.35,
    # which also admits the 0.40 negative: fpr = 1/4.
    op = M.fpr_at_recall(y, s, 0.75)
    assert op.recall >= 0.75
    assert op.fpr == pytest.approx(0.25)
    # Full recall needs the 0.15 positive, dragging in three negatives.
    op_full = M.fpr_at_recall(y, s, 1.0)
    assert op_full.recall == 1.0
    assert op_full.fpr == pytest.approx(0.75)


def test_fpr_at_recall_is_the_minimum_not_just_any_feasible_point():
    y = [0, 1, 0, 1, 0, 1]
    s = [0.1, 0.95, 0.2, 0.9, 0.3, 0.85]
    op = M.fpr_at_recall(y, s, 1.0)
    assert op.fpr == 0.0  # all positives outrank all negatives


def test_fpr_at_recall_without_positives_is_infeasible():
    op = M.fpr_at_recall([0, 0], [0.1, 0.9], 0.92)
    assert op.feasible is False
    assert "no positives" in op.note


def test_recall_and_fpr_operating_points_agree():
    rng = np.random.default_rng(11)
    y = np.r_[np.zeros(50, int), np.ones(50, int)]
    s = np.r_[rng.normal(0, 1, 50), rng.normal(1.5, 1, 50)]
    a = M.recall_at_fpr(y, s, 0.10)
    b = M.fpr_at_recall(y, s, a.recall)
    assert b.fpr <= a.fpr + 1e-12  # cannot need more FPR for the same recall


def test_confusion_at_threshold_uses_ge_convention():
    op = M.confusion_at_threshold([1, 1, 0], [0.5, 0.4, 0.5], 0.5)
    assert (op.tp, op.fp, op.fn, op.tn) == (1, 1, 1, 0)
    assert op.recall == pytest.approx(0.5)
    assert op.fpr == pytest.approx(1.0)


# ==========================================================================
# hard negatives
# ==========================================================================
def test_hard_negative_rate_per_action_counts():
    rates = M.hard_negative_rate(
        {
            "hug": [0.1, 0.2, 0.05, 0.3],          # 0 fires
            "handshake": [0.9, 0.1, 0.8, 0.2],     # 2 fires
            "high_five": [0.51, 0.5, 0.49, 0.0],   # 2 fires (>= is inclusive)
        },
        threshold=0.5,
    )
    assert rates["hug"].n_fired == 0 and rates["hug"].rate == 0.0
    assert rates["handshake"].n_fired == 2 and rates["handshake"].rate == pytest.approx(0.5)
    assert rates["high_five"].n_fired == 2


def test_hard_negative_rate_does_not_average_across_actions():
    # One catastrophic action must remain visible. Pooling would read 10%.
    rates = M.hard_negative_rate(
        {"handshake": [0.9] * 10, "hug": [0.0] * 90}, threshold=0.5
    )
    assert rates["handshake"].rate == 1.0
    assert rates["hug"].rate == 0.0
    assert M.worst_action(rates).action == "handshake"
    assert M.pooled_fire_rate(rates).rate == pytest.approx(0.10)


def test_hard_negative_rate_zero_clips_is_undefined_not_zero():
    rates = M.hard_negative_rate({"dance": []}, threshold=0.5)
    assert rates["dance"].n == 0
    assert math.isnan(rates["dance"].rate)
    assert math.isnan(rates["dance"].ci_low)
    assert M.worst_action(rates) is None


def test_hard_negative_zero_fires_still_has_a_wide_upper_bound():
    # 0/20 is NOT evidence of a 1% rate. This is the single most important
    # honesty property in the whole harness.
    rates = M.hard_negative_rate({"hug": [0.0] * 20}, threshold=0.5, target_rate=0.01)
    r = rates["hug"]
    assert r.rate == 0.0
    assert r.ci_high > 0.10
    assert r.underpowered is True


def test_hard_negative_underpowered_flag_clears_with_enough_clips():
    rates = M.hard_negative_rate({"hug": [0.0] * 400}, threshold=0.5, target_rate=0.01)
    assert rates["hug"].underpowered is False
    assert rates["hug"].ci_high < 0.01


def test_worst_action_is_deterministic_under_ties():
    rates = M.hard_negative_rate(
        {"b": [0.9, 0.0], "a": [0.9, 0.0], "c": [0.9, 0.0, 0.0, 0.9]}, threshold=0.5
    )
    # a and b tie at 0.5; c also 0.5 but with more clips -> more evidence wins.
    assert M.worst_action(rates).action == "c"


def test_hard_negative_rate_rejects_2d_input():
    with pytest.raises(ValueError, match="1-D"):
        M.hard_negative_rate({"hug": [[0.1, 0.2], [0.3, 0.4]]}, threshold=0.5)


def test_reduce_clip_scores_max_is_the_default_and_empty_clip_raises():
    out = M.reduce_clip_scores([[0.1, 0.9, 0.2], [0.0, 0.1]])
    assert out.tolist() == [0.9, 0.1]
    assert M.reduce_clip_scores([[0.1, 0.9]], how="mean").tolist() == [pytest.approx(0.5)]
    with pytest.raises(ValueError, match="no scored windows"):
        M.reduce_clip_scores([[]])


def test_wilson_interval_known_values_and_edges():
    lo, hi = M.wilson_interval(0, 20, 0.05)
    assert lo == 0.0
    assert hi == pytest.approx(0.1611, abs=1e-3)
    lo, hi = M.wilson_interval(10, 20, 0.05)
    assert lo == pytest.approx(0.2989, abs=1e-3)
    assert hi == pytest.approx(0.7011, abs=1e-3)
    assert all(math.isnan(v) for v in M.wilson_interval(0, 0))
    with pytest.raises(ValueError):
        M.wilson_interval(5, 3)


def test_rule_of_three_n():
    # ~3/target for small targets.
    assert M.rule_of_three_n(0.01) == 299
    assert M.rule_of_three_n(0.03) == 99
    with pytest.raises(ValueError):
        M.rule_of_three_n(0.0)


def test_min_clips_for_rate_matches_the_bound_the_gate_actually_uses():
    # The gate is graded on the two-sided Wilson upper bound, which is stricter
    # than the one-sided rule of three. The number the report quotes must be
    # the one that actually clears the gate.
    need = M.min_clips_for_rate(0.01)
    assert need == 381
    assert need > M.rule_of_three_n(0.01)
    assert M.wilson_interval(0, need)[1] <= 0.01
    assert M.wilson_interval(0, need - 1)[1] > 0.01


# ==========================================================================
# detection latency
# ==========================================================================
def _series(start: float, n: int, dt: float, scores):
    """Build a (t, score) pair with a regular clock."""
    return (np.arange(n) * dt + start, np.asarray(scores, dtype=float))


def test_latency_single_event_hand_computed():
    # 10 Hz. Onset at 1.0s. First sample >= 0.5 is at index 13 -> t = 1.3s.
    t = np.arange(20) * 0.1
    score = np.zeros(20)
    score[13:] = 0.9
    res = M.detection_latency(1.0, (t, score), threshold=0.5)
    assert res.n_events == 1
    assert res.n_detected == 1
    assert res.median_s == pytest.approx(0.3, abs=1e-9)
    assert res.censoring_rate == 0.0


def test_latency_never_fires_is_censored_not_dropped():
    t = np.arange(20) * 0.1
    res = M.detection_latency(1.0, (t, np.zeros(20)), threshold=0.5)
    assert res.n_censored == 1
    assert res.censoring_rate == 1.0
    assert math.isinf(res.median_s)
    assert math.isnan(res.mean_s)  # a mean over an unbounded value is undefined
    assert res.per_event[0].outcome == "censored"


def test_latency_censored_events_pull_the_median_to_infinity():
    # 3 fast detections, 4 that never fire. Dropping the censored ones would
    # report a 200ms median; the honest answer is that the median is unbounded.
    t = np.arange(20) * 0.1
    fast = np.r_[np.zeros(12), np.ones(8)]
    never = np.zeros(20)
    res = M.detection_latency(
        [1.0] * 7, [(t, fast)] * 3 + [(t, never)] * 4, threshold=0.5
    )
    assert res.n_detected == 3 and res.n_censored == 4
    assert res.censoring_rate == pytest.approx(4 / 7)
    assert math.isinf(res.median_s)
    # The detections themselves are still reported, so the failure is legible.
    assert res.latencies_s.tolist() == pytest.approx([0.2, 0.2, 0.2])


def test_latency_median_at_exactly_50pct_censoring_is_the_last_detection():
    # Boundary case, pinned deliberately. The median is the inverse-CDF /
    # Kaplan-Meier median: the smallest value v with F(v) >= 0.5. At exactly
    # 50% censoring that is the slowest detection, not +inf.
    #
    # This means the median gate ALONE cannot catch a model that detects half
    # the strikes quickly and misses the rest -- which is precisely why the
    # report carries a separate, explicit censoring-rate gate. See protocol.md.
    t = np.arange(20) * 0.1
    fast = np.r_[np.zeros(12), np.ones(8)]
    never = np.zeros(20)
    res = M.detection_latency(
        [1.0] * 6, [(t, fast)] * 3 + [(t, never)] * 3, threshold=0.5
    )
    assert res.censoring_rate == pytest.approx(0.5)
    assert res.median_s == pytest.approx(0.2)
    assert math.isinf(res.p90_s)
    assert math.isnan(res.mean_s)


def test_latency_median_is_finite_when_a_majority_is_detected():
    t = np.arange(20) * 0.1
    fast = np.r_[np.zeros(12), np.ones(8)]
    never = np.zeros(20)
    res = M.detection_latency(
        [1.0] * 5, [(t, fast)] * 4 + [(t, never)], threshold=0.5
    )
    assert res.median_s == pytest.approx(0.2)
    assert math.isinf(res.p90_s)  # 20% censored -> the p90 tail is unbounded
    assert res.censoring_rate == pytest.approx(0.2)


def test_latency_fires_before_onset_is_anticipation_not_negative_latency():
    t = np.arange(20) * 0.1
    score = np.r_[np.zeros(5), np.ones(15)]  # fires at 0.5s
    res = M.detection_latency(1.0, (t, score), threshold=0.5)
    assert res.n_anticipated == 1
    assert res.n_detected == 0
    assert res.per_event[0].latency_s == pytest.approx(-0.5)
    assert res.anticipation_lead_s.tolist() == pytest.approx([0.5])
    # It contributes 0.0, never -0.5 -- anticipation must not subsidise the
    # latency of a slow detection elsewhere in the set.
    assert res.median_s == 0.0


def test_anticipation_does_not_cancel_out_a_slow_detection():
    t = np.arange(40) * 0.1
    early = np.r_[np.zeros(5), np.ones(35)]     # fires 0.5s BEFORE onset
    slow = np.r_[np.zeros(30), np.ones(10)]     # fires 2.0s after onset
    res = M.detection_latency(
        [1.0, 1.0, 1.0], [(t, early), (t, slow), (t, slow)], threshold=0.5
    )
    assert res.n_anticipated == 1 and res.n_detected == 2
    # Contributions are [0.0, 2.0, 2.0]. If the anticipation entered as -0.5
    # the mean would be 1.17s and the whole set would look faster than it is.
    assert res.mean_s == pytest.approx(4.0 / 3.0)
    assert res.median_s == pytest.approx(2.0)
    assert res.anticipation_lead_s.tolist() == pytest.approx([0.5])
    assert res.latencies_s.tolist() == pytest.approx([2.0, 2.0])


def test_latency_premature_fire_beyond_the_horizon_is_not_a_detection():
    t = np.arange(120) * 0.1
    score = np.r_[np.ones(5), np.zeros(115)]  # fires at t=0, onset at 10.0s
    res = M.detection_latency(10.0, (t, score), threshold=0.5, anticipation_horizon_s=3.0)
    assert res.n_premature == 1
    assert res.n_anticipated == 0
    assert math.isinf(res.median_s)
    # Widening the horizon reclassifies it, which is the caller's decision.
    res2 = M.detection_latency(10.0, (t, score), threshold=0.5, anticipation_horizon_s=15.0)
    assert res2.n_anticipated == 1


def test_latency_late_fire_is_bucketed_and_excluded():
    t = np.arange(60) * 0.1
    score = np.r_[np.zeros(50), np.ones(10)]  # fires at 5.0s, onset 1.0 -> 4.0s
    res = M.detection_latency(1.0, (t, score), threshold=0.5, max_latency_s=2.0)
    assert res.n_late == 1 and res.n_detected == 0
    assert math.isinf(res.median_s)
    assert res.undetected_rate == 1.0


def test_latency_sustain_requires_consecutive_samples():
    t = np.arange(20) * 0.1
    score = np.zeros(20)
    score[5] = 0.9          # single-sample blip at 0.5s
    score[10:14] = 0.9      # real 4-sample run starting at 1.0s
    res1 = M.detection_latency(0.0, (t, score), threshold=0.5, min_sustain_samples=1)
    assert res1.per_event[0].fire_t == pytest.approx(0.5)
    res3 = M.detection_latency(0.0, (t, score), threshold=0.5, min_sustain_samples=3)
    # Blip rejected; credited at the 3rd sample of the real run = t=1.2s.
    assert res3.per_event[0].fire_t == pytest.approx(1.2)


def test_latency_credit_mode_changes_only_where_the_run_is_credited():
    t = np.arange(20) * 0.1
    score = np.zeros(20)
    score[10:16] = 0.9
    conf = M.detection_latency(0.0, (t, score), threshold=0.5, min_sustain_samples=3)
    onset = M.detection_latency(
        0.0, (t, score), threshold=0.5, min_sustain_samples=3, credit="onset_of_run"
    )
    assert conf.per_event[0].fire_t == pytest.approx(1.2)
    assert onset.per_event[0].fire_t == pytest.approx(1.0)
    assert conf.median_s > onset.median_s  # confirmation is the conservative one


def test_latency_sustain_in_seconds():
    t = np.arange(20) * 0.1
    score = np.zeros(20)
    score[4:6] = 0.9   # 2 samples, spans 0.1s -- too short for a 0.25s sustain
    score[10:16] = 0.9  # spans 0.5s
    res = M.detection_latency(0.0, (t, score), threshold=0.5, min_sustain_s=0.25)
    assert res.per_event[0].fire_t == pytest.approx(1.3)  # 1.0 + 0.3 >= 0.25s span


def test_latency_no_events_is_undefined_not_zero():
    res = M.detection_latency([], [], threshold=0.5)
    assert res.n_events == 0
    assert math.isnan(res.median_s)
    assert math.isnan(res.censoring_rate)
    assert "no events" in " ".join(res.notes)


def test_latency_empty_series_is_censored():
    res = M.detection_latency(1.0, (np.array([]), np.array([])), threshold=0.5)
    assert res.n_censored == 1


def test_latency_accepts_latency_event_objects_and_ids():
    t = np.arange(20) * 0.1
    fast = np.r_[np.zeros(12), np.ones(8)]
    events = [
        M.LatencyEvent(onset_t=1.0, t=t, score=fast, event_id="clip_a"),
        M.LatencyEvent(onset_t=1.0, t=t, score=np.zeros(20), event_id="clip_b"),
    ]
    res = M.detection_latency(None, events, threshold=0.5)
    assert [e.event_id for e in res.per_event] == ["clip_a", "clip_b"]
    assert res.per_event[1].outcome == "censored"


def test_latency_accepts_a_2col_array():
    t = np.arange(20) * 0.1
    score = np.r_[np.zeros(12), np.ones(8)]
    res = M.detection_latency(1.0, np.column_stack([t, score]), threshold=0.5)
    assert res.median_s == pytest.approx(0.2)


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"min_sustain_samples": 0}, "min_sustain_samples"),
        ({"min_sustain_s": -1.0}, "min_sustain_s"),
        ({"credit": "whatever"}, "credit"),
        ({"max_latency_s": 0.0}, "max_latency_s"),
    ],
)
def test_latency_rejects_nonsense_parameters(kwargs, msg):
    t = np.arange(5) * 0.1
    with pytest.raises(ValueError, match=msg):
        M.detection_latency(0.0, (t, np.ones(5)), threshold=0.5, **kwargs)


def test_latency_rejects_mismatched_event_counts():
    t = np.arange(5) * 0.1
    with pytest.raises(ValueError, match="onsets"):
        M.detection_latency([0.0, 1.0], [(t, np.ones(5))], threshold=0.5)


def test_latency_rejects_non_monotonic_timestamps():
    t = np.array([0.0, 0.2, 0.1, 0.3])
    with pytest.raises(ValueError, match="non-decreasing"):
        M.detection_latency(0.0, (t, np.ones(4)), threshold=0.5)


# ==========================================================================
# quantiles
# ==========================================================================
def test_empirical_quantile_is_inverse_cdf():
    v = [1.0, 2.0, 3.0, 4.0]
    assert M.empirical_quantile(v, 0.0) == 1.0
    assert M.empirical_quantile(v, 0.5) == 2.0  # smallest v with F(v) >= 0.5
    assert M.empirical_quantile(v, 0.75) == 3.0
    assert M.empirical_quantile(v, 1.0) == 4.0


def test_empirical_quantile_handles_infinity():
    v = [0.1, 0.2, float("inf"), float("inf")]
    assert M.empirical_quantile(v, 0.5) == pytest.approx(0.2)
    assert math.isinf(M.empirical_quantile(v, 0.9))


def test_empirical_quantile_empty_and_nan():
    assert math.isnan(M.empirical_quantile([], 0.5))
    with pytest.raises(ValueError, match="NaN"):
        M.empirical_quantile([1.0, float("nan")], 0.5)


# ==========================================================================
# bootstrap
# ==========================================================================
def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(60, int), np.ones(60, int)]
    s = np.r_[rng.normal(0, 1, 60), rng.normal(1.2, 1, 60)]
    ci = M.bootstrap_ci(M.roc_auc, y, s, n_boot=400, seed=1, stratify=y)
    assert ci.low < ci.point < ci.high
    assert 0.0 <= ci.low and ci.high <= 1.0
    assert ci.n_valid == 400


def test_bootstrap_ci_is_reproducible_and_seed_sensitive():
    y = np.r_[np.zeros(40, int), np.ones(40, int)]
    s = np.r_[np.linspace(0, 1, 40), np.linspace(0.5, 1.5, 40)]
    a = M.bootstrap_ci(M.roc_auc, y, s, n_boot=200, seed=5, stratify=y)
    b = M.bootstrap_ci(M.roc_auc, y, s, n_boot=200, seed=5, stratify=y)
    c = M.bootstrap_ci(M.roc_auc, y, s, n_boot=200, seed=6, stratify=y)
    assert (a.low, a.high) == (b.low, b.high)
    assert (a.low, a.high) != (c.low, c.high)


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(19)

    def width(n):
        y = np.r_[np.zeros(n, int), np.ones(n, int)]
        s = np.r_[rng.normal(0, 1, n), rng.normal(1.0, 1, n)]
        ci = M.bootstrap_ci(M.roc_auc, y, s, n_boot=300, seed=2, stratify=y)
        return ci.high - ci.low

    assert width(400) < width(25)


def test_bootstrap_ci_on_a_constant_statistic_is_a_point():
    x = np.ones(30)
    ci = M.bootstrap_ci(lambda a: float(np.mean(a)), x, n_boot=200, seed=0)
    assert ci.low == ci.high == pytest.approx(1.0)


def test_bootstrap_ci_reports_degenerate_resamples_rather_than_faking_a_number():
    # A single positive: most unstratified resamples contain no positives at
    # all, so roc_auc is NaN and there is nothing honest to report.
    y = np.array([0, 0, 0, 0, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
    ci = M.bootstrap_ci(M.roc_auc, y, s, n_boot=200, seed=0)
    assert ci.n_valid < 200
    assert ci.note != ""


def test_bootstrap_ci_stratified_preserves_class_balance():
    y = np.array([0, 0, 0, 0, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
    ci = M.bootstrap_ci(M.roc_auc, y, s, n_boot=200, seed=0, stratify=y)
    assert ci.n_valid == 200  # every resample has both classes


def test_bootstrap_ci_keeps_infinite_resamples_instead_of_dropping_them():
    # Latency quantiles are legitimately +inf under censoring. Filtering those
    # resamples out as "degenerate" would report a bounded interval for an
    # unbounded distribution -- a bounded p90 CI on a model that misses a third
    # of all strikes. Only NaN counts as degenerate.
    values = np.r_[np.full(20, 0.2), np.full(10, np.inf)]  # 33% censored
    ci = M.bootstrap_ci(
        lambda v: M.empirical_quantile(v, 0.90), values, n_boot=500, seed=0
    )
    assert math.isinf(ci.point)
    assert math.isinf(ci.high)
    assert ci.n_valid == 500  # inf resamples are valid, not dropped


def test_bootstrap_basic_method_refuses_to_invent_a_bound_for_an_unbounded_stat():
    values = np.r_[np.full(20, 0.2), np.full(10, np.inf)]
    ci = M.bootstrap_ci(
        lambda v: M.empirical_quantile(v, 0.90), values, n_boot=200, seed=0, method="basic"
    )
    assert math.isnan(ci.low) and math.isnan(ci.high)
    assert "unbounded" in ci.note


def test_bootstrap_ci_empty_input():
    ci = M.bootstrap_ci(lambda a: float(np.mean(a)), np.array([]), n_boot=50)
    assert math.isnan(ci.low) and math.isnan(ci.high)
    assert ci.n_valid == 0
    assert "empty" in ci.note


def test_bootstrap_ci_basic_method_differs_from_percentile():
    rng = np.random.default_rng(4)
    x = rng.exponential(1.0, 200)
    p = M.bootstrap_ci(lambda a: float(np.mean(a)), x, n_boot=400, seed=0, method="percentile")
    b = M.bootstrap_ci(lambda a: float(np.mean(a)), x, n_boot=400, seed=0, method="basic")
    assert p.point == b.point
    assert (p.low, p.high) != (b.low, b.high)


@pytest.mark.parametrize(
    "kwargs", [{"alpha": 0.0}, {"alpha": 1.0}, {"n_boot": 0}, {"method": "bca"}]
)
def test_bootstrap_ci_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        M.bootstrap_ci(lambda a: float(np.mean(a)), np.ones(5), **kwargs)


def test_bootstrap_ci_requires_aligned_arrays():
    with pytest.raises(ValueError, match="length"):
        M.bootstrap_ci(lambda a, b: 0.0, np.ones(5), np.ones(4))


def test_bootstrap_of_hard_negative_rate_on_20_clips_is_uselessly_wide():
    # The headline finding this harness exists to surface: with 20 clips and
    # one observed fire, the 95% interval spans an order of magnitude around
    # the 1% target, so a single run can neither pass nor fail the gate.
    clips = np.array([0.9] + [0.0] * 19)
    ci = M.bootstrap_ci(lambda a: float(np.mean(a >= 0.5)), clips, n_boot=1000, seed=0)
    assert ci.point == pytest.approx(0.05)
    assert ci.high > 0.10
