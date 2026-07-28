"""Operating-point metrics for the Argus violence detector.

Pure numpy. This module deliberately knows nothing about poses, models, torch
or video -- it consumes scores and labels only, so it can be unit-tested against
hand-built arrays with answers computed by hand.

Design principles
-----------------
1. **Operating points, not averages.** AUC is a diagnostic. The number that
   decides whether this ships is "recall at FPR <= 3%" and "fire rate on a
   handshake". Every function here reports the operating point it actually
   landed on, never an interpolated fiction.
2. **Ties are not separable.** Samples with equal scores cannot be split by any
   threshold. The curve functions collapse tied scores into a single point, so
   a model that assigns everything the same score gets AUC 0.5 and cannot be
   made to look good by lucky ordering.
3. **Undefined is not zero.** No positives -> recall is NaN, not 0.0. An event
   that never fired is censored, not "latency = 0". Anything undefined comes
   back as NaN/inf with a machine-readable flag and a human-readable note.
4. **Threshold convention:** a sample is predicted positive iff
   ``score >= threshold``. This is used everywhere, without exception.

See ``argus/eval/protocol.md`` for the definitions these functions implement and
for the judgement calls that were made where a definition was ambiguous.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "OperatingPoint",
    "ActionFireRate",
    "EventLatency",
    "LatencyResult",
    "LatencyEvent",
    "CI",
    "binary_clf_curve",
    "roc_curve",
    "pr_curve",
    "auc",
    "roc_auc",
    "average_precision",
    "confusion_at_threshold",
    "recall_at_fpr",
    "fpr_at_recall",
    "hard_negative_rate",
    "pooled_fire_rate",
    "worst_action",
    "reduce_clip_scores",
    "detection_latency",
    "bootstrap_ci",
    "wilson_interval",
    "rule_of_three_n",
    "min_clips_for_rate",
    "empirical_quantile",
]

# Relative slack used when comparing an achieved FPR/recall against a target.
# Guards against 3/100 != 0.03 style float noise; far too small to hide a real
# constraint violation.
_TOL = 1e-12


# --------------------------------------------------------------------------
# Result containers
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OperatingPoint:
    """A single realisable threshold and everything true at it.

    Attributes:
        threshold: Decision threshold; positive iff ``score >= threshold``.
            ``+inf`` means "predict nothing positive".
        recall: TP / (TP + FN). NaN when there are no positives.
        fpr: FP / (FP + TN). NaN when there are no negatives.
        precision: TP / (TP + FP). NaN when nothing is predicted positive.
        tp, fp, fn, tn: Raw counts, so the caller can re-derive anything.
        n_pos, n_neg: Class sizes of the evaluated set.
        feasible: False when the requested constraint could not be met at all.
        note: Human-readable explanation of any NaN or of an infeasible request.
    """

    threshold: float
    recall: float
    fpr: float
    precision: float
    tp: int
    fp: int
    fn: int
    tn: int
    n_pos: int
    n_neg: int
    feasible: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view (inf/NaN preserved as floats)."""
        return {
            "threshold": self.threshold,
            "recall": self.recall,
            "fpr": self.fpr,
            "precision": self.precision,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "feasible": self.feasible,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class ActionFireRate:
    """How often the detector fires on one named negative action.

    ``rate`` is a per-clip fire rate: the fraction of clips of this action for
    which the detector produced at least one positive. See
    :func:`reduce_clip_scores`.

    Attributes:
        action: Action name, e.g. ``"handshake"``.
        n: Number of clips of this action.
        n_fired: Clips with at least one score >= threshold.
        rate: ``n_fired / n``. NaN when ``n == 0`` (we never report 0% for an
            action we did not test).
        ci_low, ci_high: Wilson score interval at ``alpha``.
        alpha: Two-sided significance level used for the interval.
        threshold: Threshold the rate was computed at.
        underpowered: True when ``n`` is too small to demonstrate the target
            rate even with zero observed fires (see :func:`rule_of_three_n`).
    """

    action: str
    n: int
    n_fired: int
    rate: float
    ci_low: float
    ci_high: float
    alpha: float
    threshold: float
    underpowered: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view."""
        return {
            "action": self.action,
            "n": self.n,
            "n_fired": self.n_fired,
            "rate": self.rate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "alpha": self.alpha,
            "threshold": self.threshold,
            "underpowered": self.underpowered,
        }


#: Outcome bucket assigned to a single ground-truth event by
#: :func:`detection_latency`.
Outcome = Literal["detected", "anticipated", "premature", "late", "censored"]


@dataclass(frozen=True, slots=True)
class EventLatency:
    """Per-event detail behind a :class:`LatencyResult`.

    Attributes:
        event_id: Caller-supplied identifier (clip id is the obvious choice).
        onset_t: Ground-truth strike onset, in the same clock as the series.
        fire_t: Time the sustained positive was credited, or NaN if never.
        latency_s: ``fire_t - onset_t``. Negative means the detector fired
            before the strike (anticipation). NaN if never fired.
        outcome: One of ``detected``, ``anticipated``, ``premature``, ``late``,
            ``censored``.
        quantile_value_s: What this event contributes to the latency quantiles
            (see :class:`LatencyResult` for the mapping). May be ``+inf``.
    """

    event_id: str
    onset_t: float
    fire_t: float
    latency_s: float
    outcome: Outcome
    quantile_value_s: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view."""
        return {
            "event_id": self.event_id,
            "onset_t": self.onset_t,
            "fire_t": self.fire_t,
            "latency_s": self.latency_s,
            "outcome": self.outcome,
            "quantile_value_s": self.quantile_value_s,
        }


@dataclass(frozen=True, slots=True)
class LatencyResult:
    """Detection-latency distribution over a set of ground-truth events.

    Quantiles are computed over **every** event, never over the subset that
    happened to fire. Each event contributes:

    ==============  ===========================================================
    outcome         contribution to the quantiles
    ==============  ===========================================================
    ``detected``    its positive latency in seconds
    ``anticipated`` ``0.0`` -- the alert was already up when the strike landed
    ``late``        ``+inf`` -- fired, but outside ``max_latency_s``
    ``premature``   ``+inf`` -- fired so early it is not attributable to this
                    event; treated as an unrelated alert, not a detection
    ``censored``    ``+inf`` -- never fired
    ==============  ===========================================================

    Consequently ``median_s`` is finite iff more than half of all events were
    detected or anticipated, and ``p90_s`` is finite iff more than 90% were.
    An ``inf`` here is the honest answer, not a bug: it says the tail of the
    distribution is unbounded because those events were never detected.

    Attributes:
        n_events: Total ground-truth events considered.
        n_detected, n_anticipated, n_premature, n_late, n_censored: Bucket sizes.
        censoring_rate: ``n_censored / n_events`` -- never fired at all.
        undetected_rate: ``(n_censored + n_late + n_premature) / n_events`` --
            everything that does not count as a timely detection.
        median_s, p90_s: Inverse-CDF quantiles over all events. May be ``+inf``.
        mean_s: NaN whenever anything is censored/late/premature -- a mean is
            undefined in the presence of unbounded values, and substituting the
            observed subset would flatter the model.
        latencies_s: Finite positive latencies of ``detected`` events only.
        anticipation_lead_s: Positive numbers, seconds of lead time, for
            ``anticipated`` events.
        threshold: Threshold used.
        per_event: Full per-event breakdown.
        notes: Any caveats worth printing next to the numbers.
    """

    n_events: int
    n_detected: int
    n_anticipated: int
    n_premature: int
    n_late: int
    n_censored: int
    censoring_rate: float
    undetected_rate: float
    median_s: float
    p90_s: float
    mean_s: float
    latencies_s: NDArray[np.float64]
    anticipation_lead_s: NDArray[np.float64]
    threshold: float
    per_event: tuple[EventLatency, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self, include_events: bool = True) -> dict[str, Any]:
        """JSON-safe view."""
        out: dict[str, Any] = {
            "n_events": self.n_events,
            "n_detected": self.n_detected,
            "n_anticipated": self.n_anticipated,
            "n_premature": self.n_premature,
            "n_late": self.n_late,
            "n_censored": self.n_censored,
            "censoring_rate": self.censoring_rate,
            "undetected_rate": self.undetected_rate,
            "median_s": self.median_s,
            "p90_s": self.p90_s,
            "mean_s": self.mean_s,
            "latencies_s": [float(x) for x in self.latencies_s],
            "anticipation_lead_s": [float(x) for x in self.anticipation_lead_s],
            "threshold": self.threshold,
            "notes": list(self.notes),
        }
        if include_events:
            out["per_event"] = [e.to_dict() for e in self.per_event]
        return out


@dataclass(frozen=True, slots=True)
class LatencyEvent:
    """One ground-truth event and the verdict series recorded over it.

    Attributes:
        onset_t: Ground-truth strike onset in seconds, same clock as ``t``.
        t: (T,) ascending timestamps in seconds. Per ``schema.Frame``, this is
            the only time source -- never reconstruct it from frame index.
        score: (T,) detector score per timestamp, higher = more violent.
        event_id: Identifier for reporting.
    """

    onset_t: float
    t: NDArray[np.float64]
    score: NDArray[np.float64]
    event_id: str = ""


@dataclass(frozen=True, slots=True)
class CI:
    """A bootstrap confidence interval.

    Attributes:
        point: Statistic on the observed sample (not the bootstrap mean).
        low, high: Interval bounds.
        alpha: Two-sided significance level; the interval is ``1 - alpha``.
        n_boot: Requested resamples.
        n_valid: Resamples that produced a finite statistic. Degenerate
            resamples (e.g. one that contains no positives) are dropped and
            counted here rather than silently coerced to a number.
        method: ``"percentile"`` or ``"basic"``.
        note: Warning text when the interval should not be trusted.
    """

    point: float
    low: float
    high: float
    alpha: float
    n_boot: int
    n_valid: int
    method: str = "percentile"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view."""
        return {
            "point": self.point,
            "low": self.low,
            "high": self.high,
            "alpha": self.alpha,
            "n_boot": self.n_boot,
            "n_valid": self.n_valid,
            "method": self.method,
            "note": self.note,
        }


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def _check_binary(y_true: ArrayLike, y_score: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Coerce and validate a (labels, scores) pair.

    Raises:
        ValueError: On shape mismatch, non-1-D input, labels outside {0, 1}, or
            NaN scores. NaN scores are rejected rather than sorted arbitrarily:
            an unrankable score is a bug upstream and hiding it corrupts every
            metric downstream.
    """
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.ndim != 1 or ys.ndim != 1:
        raise ValueError(f"y_true and y_score must be 1-D, got {yt.ndim}-D and {ys.ndim}-D")
    if yt.shape != ys.shape:
        raise ValueError(f"length mismatch: y_true {yt.shape} vs y_score {ys.shape}")
    if yt.size and not np.all(np.isin(yt, (0, 1))):
        bad = np.unique(yt[~np.isin(yt, (0, 1))])
        raise ValueError(f"y_true must be binary 0/1, saw {bad.tolist()}")
    if ys.size and np.any(np.isnan(ys)):
        raise ValueError("y_score contains NaN; scores must be rankable")
    return yt.astype(np.int64, copy=False), ys


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------
def binary_clf_curve(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Cumulative TP/FP counts at every *realisable* threshold.

    Tied scores are collapsed into one threshold: no threshold can separate
    samples that share a score, so pretending otherwise would invent operating
    points the model cannot reach.

    The first entry is always the "predict nothing" point (threshold ``+inf``,
    0 TP, 0 FP), so the returned curve always contains at least one point even
    for empty input.

    Args:
        y_true: (N,) binary labels in {0, 1}.
        y_score: (N,) scores, higher = more likely positive.

    Returns:
        ``(fps, tps, thresholds)``, each of length K+1 where K is the number of
        distinct scores, ordered by **descending** threshold. At index i, all
        samples with ``score >= thresholds[i]`` are predicted positive.

    Raises:
        ValueError: See :func:`_check_binary`.
    """
    yt, ys = _check_binary(y_true, y_score)
    if yt.size == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.array([np.inf], dtype=np.float64),
        )

    order = np.argsort(-ys, kind="mergesort")
    s = ys[order]
    y = yt[order]

    tps_all = np.cumsum(y, dtype=np.int64)
    fps_all = np.cumsum(1 - y, dtype=np.int64)

    # Keep only the last index of each run of equal scores.
    last_of_run = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]

    tps = np.r_[0, tps_all[last_of_run]].astype(np.int64)
    fps = np.r_[0, fps_all[last_of_run]].astype(np.int64)
    thresholds = np.r_[np.inf, s[last_of_run]].astype(np.float64)
    return fps, tps, thresholds


def roc_curve(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """ROC curve over realisable thresholds.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.

    Returns:
        ``(fpr, tpr, thresholds)`` ordered by descending threshold, starting at
        (0, 0) with threshold ``+inf``. If one class is absent its axis is all
        NaN -- an ROC curve is not defined without both classes and we refuse
        to draw the flattering straight line.
    """
    fps, tps, thr = binary_clf_curve(y_true, y_score)
    n_pos = int(tps[-1])
    n_neg = int(fps[-1])
    fpr = fps / n_neg if n_neg > 0 else np.full(fps.shape, np.nan)
    tpr = tps / n_pos if n_pos > 0 else np.full(tps.shape, np.nan)
    return fpr.astype(np.float64), tpr.astype(np.float64), thr


def pr_curve(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Precision-recall curve over realisable thresholds.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.

    Returns:
        ``(precision, recall, thresholds)`` ordered by descending threshold.
        The leading "predict nothing" point has undefined precision and is
        reported as NaN rather than the conventional 1.0, because a model that
        predicts nothing has not achieved perfect precision.
    """
    fps, tps, thr = binary_clf_curve(y_true, y_score)
    n_pos = int(tps[-1])
    predicted_pos = tps + fps
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted_pos > 0, tps / np.maximum(predicted_pos, 1), np.nan)
    recall = tps / n_pos if n_pos > 0 else np.full(tps.shape, np.nan)
    return precision.astype(np.float64), recall.astype(np.float64), thr


def auc(x: ArrayLike, y: ArrayLike) -> float:
    """Trapezoidal area under a curve, sorted by ``x``.

    Args:
        x: (K,) x coordinates.
        y: (K,) y coordinates.

    Returns:
        The area, or NaN if fewer than two points or any coordinate is NaN.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have the same shape, got {xa.shape} vs {ya.shape}")
    if xa.size < 2 or np.any(np.isnan(xa)) or np.any(np.isnan(ya)):
        return float("nan")
    order = np.argsort(xa, kind="mergesort")
    return float(np.trapezoid(ya[order], xa[order]))


def roc_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Area under the ROC curve.

    A diagnostic, not a ship gate: AUC averages over operating points we would
    never deploy at. Reported so a ranking regression is visible, and labelled
    as non-gating everywhere it is printed.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.

    Returns:
        AUC in [0, 1], or NaN if either class is absent (undefined, not 0.5).
        All-tied scores give exactly 0.5.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if fpr.size < 2 or np.any(np.isnan(fpr)) or np.any(np.isnan(tpr)):
        return float("nan")
    return float(np.trapezoid(tpr, fpr))


def average_precision(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Average precision: ``sum_k (R_k - R_{k-1}) * P_k``.

    Uses the step-wise (rectangular) sum rather than trapezoidal interpolation
    of the PR curve, which is known to be optimistically biased.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.

    Returns:
        AP in [0, 1], or NaN if there are no positives.
    """
    precision, recall, _ = pr_curve(y_true, y_score)
    if np.all(np.isnan(recall)):
        return float("nan")
    d_recall = np.diff(recall)
    p = precision[1:]
    contrib = np.where(d_recall > 0, d_recall * np.nan_to_num(p, nan=0.0), 0.0)
    return float(np.sum(contrib))


# --------------------------------------------------------------------------
# Operating points
# --------------------------------------------------------------------------
def _operating_point_at(
    fps: NDArray[np.int64],
    tps: NDArray[np.int64],
    thresholds: NDArray[np.float64],
    idx: int,
    n_pos: int,
    n_neg: int,
    *,
    feasible: bool = True,
    note: str = "",
) -> OperatingPoint:
    """Build an :class:`OperatingPoint` from a curve index."""
    tp = int(tps[idx])
    fp = int(fps[idx])
    fn = n_pos - tp
    tn = n_neg - fp
    return OperatingPoint(
        threshold=float(thresholds[idx]),
        recall=tp / n_pos if n_pos > 0 else float("nan"),
        fpr=fp / n_neg if n_neg > 0 else float("nan"),
        precision=tp / (tp + fp) if (tp + fp) > 0 else float("nan"),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        n_pos=n_pos,
        n_neg=n_neg,
        feasible=feasible,
        note=note,
    )


def confusion_at_threshold(y_true: ArrayLike, y_score: ArrayLike, threshold: float) -> OperatingPoint:
    """Evaluate one explicitly chosen threshold.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.
        threshold: Positive iff ``score >= threshold``.

    Returns:
        The :class:`OperatingPoint` at exactly that threshold. Recall is NaN if
        there are no positives; FPR is NaN if there are no negatives.
    """
    yt, ys = _check_binary(y_true, y_score)
    pred = ys >= threshold
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    tp = int(np.sum(pred & (yt == 1)))
    fp = int(np.sum(pred & (yt == 0)))
    notes = []
    if n_pos == 0:
        notes.append("no positives in set: recall undefined")
    if n_neg == 0:
        notes.append("no negatives in set: FPR undefined")
    if yt.size == 0:
        notes.append("empty input")
    return OperatingPoint(
        threshold=float(threshold),
        recall=tp / n_pos if n_pos > 0 else float("nan"),
        fpr=fp / n_neg if n_neg > 0 else float("nan"),
        precision=tp / (tp + fp) if (tp + fp) > 0 else float("nan"),
        tp=tp,
        fp=fp,
        fn=n_pos - tp,
        tn=n_neg - fp,
        n_pos=n_pos,
        n_neg=n_neg,
        feasible=yt.size > 0,
        note="; ".join(notes),
    )


def recall_at_fpr(y_true: ArrayLike, y_score: ArrayLike, max_fpr: float) -> OperatingPoint:
    """Highest recall achievable without exceeding ``max_fpr``.

    **No interpolation.** Scikit-learn-style partial-AUC code interpolates
    between curve vertices; that invents an operating point no threshold can
    reach, which for a small eval set can overstate recall by several points.
    We return the best *realisable* threshold and report the FPR it actually
    achieves, which is always ``<= max_fpr``.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.
        max_fpr: Upper bound on false-positive rate, in [0, 1].

    Returns:
        The :class:`OperatingPoint` with maximal recall subject to
        ``fpr <= max_fpr``. Always feasible when negatives exist (threshold
        ``+inf`` gives FPR 0). ``feasible=False`` with an explanatory note when
        the set has no negatives (FPR is undefined) or is empty.

    Raises:
        ValueError: If ``max_fpr`` is outside [0, 1] or not finite.
    """
    if not np.isfinite(max_fpr) or not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be a finite value in [0, 1], got {max_fpr!r}")
    fps, tps, thr = binary_clf_curve(y_true, y_score)
    n_pos = int(tps[-1])
    n_neg = int(fps[-1])
    if n_neg == 0:
        return _operating_point_at(
            fps, tps, thr, 0, n_pos, n_neg,
            feasible=False,
            note="no negatives in set: FPR is undefined, cannot constrain it",
        )
    fpr = fps / n_neg
    ok = np.nonzero(fpr <= max_fpr + _TOL * max(1.0, max_fpr))[0]
    # ok is never empty: index 0 is the predict-nothing point with FPR 0.
    idx = int(ok[np.argmax(tps[ok])])
    note = "" if n_pos > 0 else "no positives in set: recall undefined"
    return _operating_point_at(fps, tps, thr, idx, n_pos, n_neg, note=note)


def fpr_at_recall(y_true: ArrayLike, y_score: ArrayLike, min_recall: float) -> OperatingPoint:
    """Lowest FPR achievable while holding recall at or above ``min_recall``.

    The mirror of :func:`recall_at_fpr`, and equally uninterpolated.

    Args:
        y_true: (N,) binary labels.
        y_score: (N,) scores.
        min_recall: Recall floor, in [0, 1].

    Returns:
        The :class:`OperatingPoint` minimising FPR subject to
        ``recall >= min_recall``. ``feasible=False`` when there are no
        positives (recall undefined, so the constraint is meaningless).

    Raises:
        ValueError: If ``min_recall`` is outside [0, 1] or not finite.
    """
    if not np.isfinite(min_recall) or not (0.0 <= min_recall <= 1.0):
        raise ValueError(f"min_recall must be a finite value in [0, 1], got {min_recall!r}")
    fps, tps, thr = binary_clf_curve(y_true, y_score)
    n_pos = int(tps[-1])
    n_neg = int(fps[-1])
    if n_pos == 0:
        return _operating_point_at(
            fps, tps, thr, 0, n_pos, n_neg,
            feasible=False,
            note="no positives in set: recall is undefined, cannot constrain it",
        )
    tpr = tps / n_pos
    ok = np.nonzero(tpr >= min_recall - _TOL)[0]
    if ok.size == 0:  # pragma: no cover - tpr always reaches 1.0 at the last index
        return _operating_point_at(
            fps, tps, thr, len(thr) - 1, n_pos, n_neg,
            feasible=False,
            note=f"recall {min_recall:.4g} unreachable",
        )
    idx = int(ok[np.argmin(fps[ok])])
    note = "" if n_neg > 0 else "no negatives in set: FPR undefined"
    return _operating_point_at(fps, tps, thr, idx, n_pos, n_neg, note=note)


# --------------------------------------------------------------------------
# Hard negatives
# --------------------------------------------------------------------------
def reduce_clip_scores(
    windows_by_clip: Sequence[ArrayLike],
    how: Literal["max", "mean", "last"] = "max",
) -> NDArray[np.float64]:
    """Collapse per-window scores to one score per clip.

    "Does it fire on a hug" is a per-clip question: a single spurious window in
    a four-second hug is a false alarm the operator sees. The default ``max``
    therefore reflects what a user experiences. ``mean`` would average the
    failure away and is offered only for diagnostics.

    Args:
        windows_by_clip: One array of window scores per clip. Empty clips are
            not allowed -- a clip with no scored window is a pipeline bug, not
            a non-firing clip.
        how: Reduction. ``max`` (default), ``mean`` or ``last``.

    Returns:
        (n_clips,) float array.

    Raises:
        ValueError: On an empty clip or unknown reduction.
    """
    if how not in ("max", "mean", "last"):
        raise ValueError(f"unknown reduction {how!r}")
    out = np.empty(len(windows_by_clip), dtype=np.float64)
    for i, w in enumerate(windows_by_clip):
        arr = np.asarray(w, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError(f"clip {i} has no scored windows; cannot reduce (pipeline bug?)")
        if np.any(np.isnan(arr)):
            raise ValueError(f"clip {i} contains NaN scores")
        out[i] = arr.max() if how == "max" else (arr.mean() if how == "mean" else arr[-1])
    return out


def hard_negative_rate(
    scores_by_action: Mapping[str, ArrayLike],
    threshold: float,
    *,
    alpha: float = 0.05,
    target_rate: float | None = None,
) -> dict[str, ActionFireRate]:
    """Per-action fire rate on hard negatives.

    This is the metric that decides whether the product ships. It is reported
    per action and never pooled by default, because "1% overall" can hide "12%
    on handshakes" -- and handshakes are not rare in the deployment.

    Args:
        scores_by_action: ``{action_name: clip_scores}``. Each value is a 1-D
            array with **one score per clip** (see :func:`reduce_clip_scores`).
        threshold: Fire iff ``score >= threshold``.
        alpha: Two-sided level for the Wilson score interval (default 5%).
        target_rate: If given, each action is flagged ``underpowered`` when its
            sample size is too small to demonstrate that target even with zero
            observed fires.

    Returns:
        ``{action_name: ActionFireRate}``, one entry per input action. Actions
        with zero clips get ``rate = NaN``, never 0.0.

    Raises:
        ValueError: On non-1-D or NaN-containing score arrays.
    """
    need_n = min_clips_for_rate(target_rate, alpha) if target_rate is not None else None
    out: dict[str, ActionFireRate] = {}
    for action, scores in scores_by_action.items():
        arr = np.asarray(scores, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"scores for {action!r} must be 1-D (one score per clip), got {arr.ndim}-D")
        if arr.size and np.any(np.isnan(arr)):
            raise ValueError(f"scores for {action!r} contain NaN")
        n = int(arr.size)
        n_fired = int(np.sum(arr >= threshold))
        rate = n_fired / n if n > 0 else float("nan")
        lo, hi = wilson_interval(n_fired, n, alpha)
        out[action] = ActionFireRate(
            action=action,
            n=n,
            n_fired=n_fired,
            rate=rate,
            ci_low=lo,
            ci_high=hi,
            alpha=alpha,
            threshold=float(threshold),
            underpowered=bool(need_n is not None and n < need_n),
        )
    return out


def pooled_fire_rate(rates: Mapping[str, ActionFireRate], alpha: float = 0.05) -> ActionFireRate:
    """Pool per-action fire rates into one clip-weighted rate.

    Provided for completeness, and always printed *below* the per-action table
    so it cannot be mistaken for the gate. Pooling is dominated by whichever
    action you happened to record the most clips of.

    Args:
        rates: Output of :func:`hard_negative_rate`.
        alpha: Two-sided level for the Wilson interval.

    Returns:
        An :class:`ActionFireRate` named ``"POOLED"``.
    """
    n = sum(r.n for r in rates.values())
    k = sum(r.n_fired for r in rates.values())
    lo, hi = wilson_interval(k, n, alpha)
    thr = next(iter(rates.values())).threshold if rates else float("nan")
    return ActionFireRate(
        action="POOLED",
        n=n,
        n_fired=k,
        rate=k / n if n > 0 else float("nan"),
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        threshold=thr,
    )


def worst_action(rates: Mapping[str, ActionFireRate]) -> ActionFireRate | None:
    """The action with the highest fire rate -- the one that blocks the ship.

    Args:
        rates: Output of :func:`hard_negative_rate`.

    Returns:
        The worst :class:`ActionFireRate`, or None if ``rates`` is empty or no
        action has any clips. Ties break on the larger sample size (more
        evidence), then alphabetically, so the answer is deterministic.
    """
    usable = [r for r in rates.values() if r.n > 0]
    if not usable:
        return None
    return max(usable, key=lambda r: (r.rate, r.n, r.action))


# --------------------------------------------------------------------------
# Detection latency
# --------------------------------------------------------------------------
def _as_series(obj: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalise one verdict series to ``(t, score)`` float arrays."""
    if isinstance(obj, LatencyEvent):
        t, s = obj.t, obj.score
    elif isinstance(obj, Mapping):
        t, s = obj["t"], obj["score"]
    elif isinstance(obj, (list, tuple)) and len(obj) == 2:
        t, s = obj[0], obj[1]
    else:
        a = np.asarray(obj, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError(
                "verdict series must be a (t, score) pair, a (T, 2) array, "
                f"a LatencyEvent or a mapping; got shape {getattr(a, 'shape', None)}"
            )
        t, s = a[:, 0], a[:, 1]
    ta = np.asarray(t, dtype=np.float64).ravel()
    sa = np.asarray(s, dtype=np.float64).ravel()
    if ta.shape != sa.shape:
        raise ValueError(f"series t/score length mismatch: {ta.shape} vs {sa.shape}")
    if ta.size:
        if np.any(~np.isfinite(ta)):
            raise ValueError("series timestamps must be finite")
        if np.any(np.diff(ta) < 0):
            raise ValueError("series timestamps must be non-decreasing")
        if np.any(np.isnan(sa)):
            raise ValueError("series scores contain NaN")
    return ta, sa


def _first_sustained(
    t: NDArray[np.float64],
    score: NDArray[np.float64],
    threshold: float,
    min_sustain_s: float,
    min_sustain_samples: int,
    credit: str,
) -> float:
    """Time of the first sustained positive, or NaN if there is none."""
    if t.size == 0:
        return float("nan")
    above = score >= threshold
    if not np.any(above):
        return float("nan")
    # Run boundaries over the boolean mask.
    padded = np.r_[False, above, False]
    starts = np.nonzero(~padded[:-1] & padded[1:])[0]
    ends = np.nonzero(padded[:-1] & ~padded[1:])[0] - 1  # inclusive
    for i, j in zip(starts, ends, strict=True):
        # Earliest k in [i, j] satisfying both sustain conditions.
        k_by_count = i + max(min_sustain_samples - 1, 0)
        if k_by_count > j:
            continue
        span_ok = np.nonzero(t[i : j + 1] - t[i] >= min_sustain_s)[0]
        if span_ok.size == 0:
            continue
        k = max(int(k_by_count), int(i + span_ok[0]))
        if k > j:
            continue
        return float(t[i] if credit == "onset_of_run" else t[k])
    return float("nan")


def detection_latency(
    event_onset_t: float | Sequence[float] | None,
    verdict_series: Any,
    threshold: float,
    *,
    min_sustain_s: float = 0.0,
    min_sustain_samples: int = 1,
    credit: Literal["confirmation", "onset_of_run"] = "confirmation",
    anticipation_horizon_s: float = 3.0,
    max_latency_s: float | None = None,
    event_ids: Sequence[str] | None = None,
) -> LatencyResult:
    """Time from ground-truth strike onset to the first sustained positive.

    A "sustained positive" is the first run of consecutive samples with
    ``score >= threshold`` that satisfies both sustain conditions. Two things
    are handled explicitly because both are easy to fudge:

    * **Fires before onset.** Negative latency is anticipation, not a fast
      detection, so it never enters the latency numbers as a negative value.
      Anticipated events contribute ``0.0`` to the quantiles (the alert was
      already up when the strike landed) and their lead times are reported
      separately in ``anticipation_lead_s``. A fire more than
      ``anticipation_horizon_s`` before onset is bucketed ``premature``: it is
      too early to be attributable to the strike and is treated as an
      unrelated alert, i.e. an undetected event.
    * **Never fires.** Censored events are *not* dropped. They enter the
      quantiles as ``+inf``, so a median over a set where 60% never fired comes
      back ``inf`` rather than looking fast. ``censoring_rate`` is always
      reported alongside.

    Args:
        event_onset_t: Onset time per event, in the same clock as the series.
            A bare float means a single event. ``None`` is allowed only when
            ``verdict_series`` is a sequence of :class:`LatencyEvent`.
        verdict_series: One series per event, each a ``(t, score)`` pair, an
            ``(T, 2)`` array, a :class:`LatencyEvent` or a mapping with keys
            ``t``/``score``. A single series is accepted when
            ``event_onset_t`` is a scalar.
        threshold: Fire iff ``score >= threshold``.
        min_sustain_s: Minimum wall-clock duration the run must hold. Default
            0.0 (a single sample fires).
        min_sustain_samples: Minimum consecutive samples. Default 1.
        credit: ``"confirmation"`` (default, conservative) credits the sample
            at which the sustain condition is *met* -- that is when a real
            system could raise the alert. ``"onset_of_run"`` credits the first
            sample over threshold, which understates latency by the sustain
            window.
        anticipation_horizon_s: How far before onset a fire still counts as
            anticipating this event. Default 3.0s, matching
            ``DyadVerdict.p_anticipate``'s ~3s horizon.
        max_latency_s: Detections slower than this are bucketed ``late`` and
            treated as undetected. ``None`` (default) means no cap.
        event_ids: Optional per-event identifiers for the report.

    Returns:
        A :class:`LatencyResult`. See that class for the exact quantile
        contribution of each bucket.

    Raises:
        ValueError: On mismatched lengths, malformed series, non-monotonic
            timestamps, or nonsensical sustain parameters.
    """
    if min_sustain_s < 0:
        raise ValueError(f"min_sustain_s must be >= 0, got {min_sustain_s}")
    if min_sustain_samples < 1:
        raise ValueError(f"min_sustain_samples must be >= 1, got {min_sustain_samples}")
    if credit not in ("confirmation", "onset_of_run"):
        raise ValueError(f"credit must be 'confirmation' or 'onset_of_run', got {credit!r}")
    if anticipation_horizon_s < 0:
        raise ValueError(f"anticipation_horizon_s must be >= 0, got {anticipation_horizon_s}")
    if max_latency_s is not None and not (max_latency_s > 0):
        raise ValueError(f"max_latency_s must be > 0 or None, got {max_latency_s}")

    # ---- normalise into a list of (onset, t, score, id) -------------------
    events: list[tuple[float, NDArray[np.float64], NDArray[np.float64], str]] = []
    if event_onset_t is None:
        seq = list(verdict_series)
        if any(not isinstance(e, LatencyEvent) for e in seq):
            raise ValueError("event_onset_t=None requires verdict_series to be LatencyEvent objects")
        for i, e in enumerate(seq):
            t, s = _as_series(e)
            events.append((float(e.onset_t), t, s, e.event_id or f"event_{i}"))
    elif isinstance(event_onset_t, (int, float, np.number)):
        t, s = _as_series(verdict_series)
        events.append((float(event_onset_t), t, s, "event_0"))
    else:
        onsets = [float(o) for o in event_onset_t]  # type: ignore[union-attr]
        series = list(verdict_series)
        if len(onsets) != len(series):
            raise ValueError(f"got {len(onsets)} onsets but {len(series)} verdict series")
        for i, (o, ser) in enumerate(zip(onsets, series, strict=True)):
            t, s = _as_series(ser)
            events.append((o, t, s, f"event_{i}"))
    if event_ids is not None:
        if len(event_ids) != len(events):
            raise ValueError(f"got {len(event_ids)} event_ids but {len(events)} events")
        events = [(o, t, s, str(eid)) for (o, t, s, _), eid in zip(events, event_ids, strict=True)]
    for o, _t, _s, eid in events:
        if not np.isfinite(o):
            raise ValueError(f"event {eid!r} has non-finite onset {o}")

    # ---- classify ---------------------------------------------------------
    per_event: list[EventLatency] = []
    n_detected = n_anticipated = n_premature = n_late = n_censored = 0
    latencies: list[float] = []
    leads: list[float] = []
    notes: list[str] = []

    for onset, t, s, eid in events:
        fire_t = _first_sustained(t, s, threshold, min_sustain_s, min_sustain_samples, credit)
        if np.isnan(fire_t):
            outcome: Outcome = "censored"
            lat = float("nan")
            qv = float("inf")
            n_censored += 1
        else:
            lat = fire_t - onset
            if lat < 0.0:
                if -lat <= anticipation_horizon_s:
                    outcome = "anticipated"
                    qv = 0.0
                    leads.append(-lat)
                    n_anticipated += 1
                else:
                    outcome = "premature"
                    qv = float("inf")
                    n_premature += 1
            elif max_latency_s is not None and lat > max_latency_s:
                outcome = "late"
                qv = float("inf")
                n_late += 1
            else:
                outcome = "detected"
                qv = lat
                latencies.append(lat)
                n_detected += 1
        per_event.append(
            EventLatency(
                event_id=eid,
                onset_t=onset,
                fire_t=fire_t,
                latency_s=lat,
                outcome=outcome,
                quantile_value_s=qv,
            )
        )

    n = len(events)
    quantile_inputs = np.array([e.quantile_value_s for e in per_event], dtype=np.float64)
    censoring_rate = n_censored / n if n else float("nan")
    undetected_rate = (n_censored + n_late + n_premature) / n if n else float("nan")
    median_s = empirical_quantile(quantile_inputs, 0.5)
    p90_s = empirical_quantile(quantile_inputs, 0.90)
    any_unbounded = bool(np.any(np.isinf(quantile_inputs)))
    mean_s = float("nan") if (any_unbounded or n == 0) else float(np.mean(quantile_inputs))

    if n == 0:
        notes.append("no events supplied: latency undefined")
    if n_censored:
        notes.append(f"{n_censored}/{n} events never fired (censored, counted as +inf)")
    if n_late:
        notes.append(f"{n_late}/{n} events fired later than max_latency_s={max_latency_s}")
    if n_premature:
        notes.append(
            f"{n_premature}/{n} events fired >{anticipation_horizon_s}s before onset "
            "(premature, not attributed to the event)"
        )
    if any_unbounded:
        notes.append("mean is undefined under censoring and is reported as NaN")
    if np.isinf(median_s):
        notes.append("median is +inf: at least half of all events were not detected in time")
    elif np.isinf(p90_s):
        notes.append("p90 is +inf: more than 10% of events were not detected in time")

    return LatencyResult(
        n_events=n,
        n_detected=n_detected,
        n_anticipated=n_anticipated,
        n_premature=n_premature,
        n_late=n_late,
        n_censored=n_censored,
        censoring_rate=censoring_rate,
        undetected_rate=undetected_rate,
        median_s=median_s,
        p90_s=p90_s,
        mean_s=mean_s,
        latencies_s=np.asarray(latencies, dtype=np.float64),
        anticipation_lead_s=np.asarray(leads, dtype=np.float64),
        threshold=float(threshold),
        per_event=tuple(per_event),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------
# Uncertainty
# --------------------------------------------------------------------------
def empirical_quantile(values: ArrayLike, q: float) -> float:
    """Inverse-CDF (type-1) empirical quantile: smallest v with ``F(v) >= q``.

    Chosen over numpy's default linear interpolation because the latency
    distribution deliberately contains ``+inf`` for censored events, and
    interpolating against infinity is meaningless. This is also the standard
    definition of a median survival time, so our latency medians mean the same
    thing as everyone else's.

    Args:
        values: (N,) values, may contain ``+inf``. NaN is rejected.
        q: Quantile in [0, 1].

    Returns:
        The quantile, possibly ``+inf``. NaN for empty input.

    Raises:
        ValueError: If ``q`` is outside [0, 1] or values contain NaN.
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return float("nan")
    if np.any(np.isnan(v)):
        raise ValueError("empirical_quantile does not accept NaN; classify those values first")
    v = np.sort(v)
    idx = int(np.ceil(q * v.size)) - 1
    return float(v[min(max(idx, 0), v.size - 1)])


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation).

    Accurate to ~1.15e-9 over the whole range, which is far beyond anything a
    Wilson interval needs. Implemented here so this module stays numpy-only.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = np.sqrt(-2 * np.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        return float(num / den)
    if p > p_high:
        q = np.sqrt(-2 * np.log(1 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        return float(-num / den)
    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    return float(num / den)


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Used instead of the normal approximation because our per-action samples are
    tiny and often have zero fires, where the normal interval collapses to
    [0, 0] and lies about how much we know.

    Args:
        k: Successes (clips that fired).
        n: Trials (clips).
        alpha: Two-sided significance level.

    Returns:
        ``(low, high)`` clipped to [0, 1]. ``(nan, nan)`` when ``n == 0``.

    Raises:
        ValueError: If ``k`` is outside [0, n] or ``alpha`` outside (0, 1).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return (float("nan"), float("nan"))
    z = _norm_ppf(1.0 - alpha / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def rule_of_three_n(target_rate: float, alpha: float = 0.05) -> int:
    """Clips needed before "zero fires" can demonstrate a rate <= target.

    The rule of three: with 0 events in n trials, the upper confidence bound on
    the rate is about ``3/n`` at 95%. To claim a 1% fire rate you need roughly
    300 clips of that action -- 20 clips can only bound it at ~15%.

    Args:
        target_rate: The rate you want to be able to demonstrate, in (0, 1].
        alpha: Two-sided significance level (the bound is one-sided upper).

    Returns:
        The minimum n, rounded up.

    Raises:
        ValueError: If ``target_rate`` is outside (0, 1].
    """
    if not (0.0 < target_rate <= 1.0):
        raise ValueError(f"target_rate must be in (0, 1], got {target_rate}")
    # Upper bound with 0/n is 1 - alpha^(1/n); solve for n.
    return int(np.ceil(np.log(alpha) / np.log(1.0 - target_rate)))


def min_clips_for_rate(target_rate: float, alpha: float = 0.05) -> int:
    """Clips needed for a *clean run* to actually clear the gate.

    :func:`rule_of_three_n` is the familiar one-sided heuristic. This is the
    number the report really needs, because the gate is graded against the
    two-sided Wilson upper bound. For ``k = 0`` that bound simplifies to
    ``z^2 / (n + z^2)``, so ``n >= z^2 (1 - target) / target``.

    It is strictly larger than the rule of three -- for a 1% target, 381 clips
    rather than 299. Reporting the smaller number would let an action be
    declared adequately sampled and then fail the gate anyway.

    Args:
        target_rate: Rate to be demonstrated, in (0, 1].
        alpha: Two-sided significance level.

    Returns:
        Minimum clips, rounded up.

    Raises:
        ValueError: If ``target_rate`` is outside (0, 1] or ``alpha`` outside (0, 1).
    """
    if not (0.0 < target_rate <= 1.0):
        raise ValueError(f"target_rate must be in (0, 1], got {target_rate}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    z = _norm_ppf(1.0 - alpha / 2.0)
    return int(np.ceil(z * z * (1.0 - target_rate) / target_rate))


def bootstrap_ci(
    statistic: Callable[..., float],
    *data: ArrayLike,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | np.random.Generator | None = 0,
    stratify: ArrayLike | None = None,
    method: Literal["percentile", "basic"] = "percentile",
) -> CI:
    """Nonparametric bootstrap confidence interval for any scalar statistic.

    Our eval sets are small -- 40 staged clips, a couple of hundred windows. A
    point estimate on that much data is close to noise, so every headline
    number in the report carries one of these.

    Resampling is paired: all arrays in ``data`` are indexed with the same
    bootstrap indices, so ``(y_true, y_score)`` stay aligned.

    Args:
        statistic: Callable taking the resampled arrays positionally and
            returning a float. May return NaN for a degenerate resample; those
            are dropped and counted. ``+/-inf`` is *not* treated as degenerate,
            because for a censored latency quantile it is the correct answer.
        *data: One or more equal-length arrays, resampled along axis 0.
        n_boot: Number of resamples.
        alpha: Two-sided level; the interval covers ``1 - alpha``.
        seed: Seed or ``Generator``. Defaults to 0 so reports are reproducible.
        stratify: Optional (N,) group labels. Resampling is done within group,
            preserving class balance. Strongly recommended for ROC-type
            statistics with few positives, otherwise many resamples are
            degenerate.
        method: ``"percentile"`` (default) or ``"basic"`` (reverse percentile).

    Returns:
        A :class:`CI`. ``low``/``high`` are NaN when fewer than 2% of resamples
        produced a defined (non-NaN) statistic; ``n_valid`` always reports how
        many did, and ``note`` flags an unreliable interval rather than hiding
        it. Percentiles use the inverse-CDF definition so an unbounded
        bootstrap distribution yields an unbounded bound rather than NaN.

    Raises:
        ValueError: On empty/mismatched data, bad ``alpha``/``n_boot``, or an
            unknown method.
    """
    if not data:
        raise ValueError("bootstrap_ci needs at least one data array")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if method not in ("percentile", "basic"):
        raise ValueError(f"unknown method {method!r}")

    arrays = [np.asarray(d) for d in data]
    n = arrays[0].shape[0]
    for a in arrays[1:]:
        if a.shape[0] != n:
            raise ValueError(f"all data arrays must share length {n}, got {a.shape[0]}")
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), alpha, n_boot, 0, method,
                  "empty input: nothing to resample")

    point = float(statistic(*arrays))
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    if stratify is None:
        groups = [np.arange(n)]
    else:
        strat = np.asarray(stratify).ravel()
        if strat.shape[0] != n:
            raise ValueError(f"stratify must have length {n}, got {strat.shape[0]}")
        groups = [np.nonzero(strat == g)[0] for g in np.unique(strat)]

    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in groups])
        try:
            stats[b] = float(statistic(*[a[idx] for a in arrays]))
        except (ValueError, ZeroDivisionError, IndexError):
            stats[b] = np.nan

    # Only NaN counts as degenerate. +/-inf is dropped by no filter here: for a
    # censored latency quantile, `inf` is the true value of that resample, and
    # discarding those resamples would report a bounded interval for an
    # unbounded distribution -- the exact failure this harness exists to catch.
    valid = stats[~np.isnan(stats)]
    n_valid = int(valid.size)
    note = ""
    if n_valid < max(2, int(0.02 * n_boot)):
        return CI(point, float("nan"), float("nan"), alpha, n_boot, n_valid, method,
                  f"only {n_valid}/{n_boot} resamples produced a defined statistic; "
                  "interval not reportable (sample almost certainly too small)")
    if n_valid < int(0.9 * n_boot):
        note = (f"{n_boot - n_valid}/{n_boot} resamples were degenerate (NaN) and dropped; "
                "interval is optimistic -- consider stratify=y_true")

    # Inverse-CDF percentiles rather than np.quantile's linear interpolation:
    # interpolating towards +inf yields inf or NaN. At n_boot in the thousands
    # the difference on a finite statistic is under one part in a thousand.
    lo_q = empirical_quantile(valid, alpha / 2.0)
    hi_q = empirical_quantile(valid, 1.0 - alpha / 2.0)
    if method == "percentile":
        low, high = lo_q, hi_q
    else:  # basic / reverse percentile
        if not (np.isfinite(point) and np.isfinite(lo_q) and np.isfinite(hi_q)):
            return CI(point, float("nan"), float("nan"), alpha, n_boot, n_valid, method,
                      "basic (reverse percentile) interval is undefined when the statistic "
                      "or its bootstrap distribution is unbounded; use method='percentile'")
        low, high = 2 * point - hi_q, 2 * point - lo_q
    return CI(point, low, high, alpha, n_boot, n_valid, method, note)
