"""Argus evaluation harness.

The measurement that decides whether this product ships is not accuracy on a
benchmark. It is: *how often does it fire on a hug, a handshake, a high-five,
dancing, jogging, or someone waving at a friend.* Everything in this package is
built so that number cannot be averaged away, rounded off, or quietly computed
on the subset of clips where the model happened to behave.

Modules:
    metrics: Pure-numpy operating-point metrics (ROC/PR, recall@FPR, per-action
        hard-negative rates, censoring-aware detection latency, bootstrap CIs).
    report: Turns raw predictions + labels into one readable stdout table and a
        JSON artefact, with an explicit SHIP / NO-SHIP verdict.

See ``protocol.md`` in this directory for the measurement protocol and the
exact definition behind every number.
"""

from __future__ import annotations

from argus.eval.metrics import (
    CI,
    ActionFireRate,
    EventLatency,
    LatencyEvent,
    LatencyResult,
    OperatingPoint,
    average_precision,
    bootstrap_ci,
    confusion_at_threshold,
    detection_latency,
    empirical_quantile,
    fpr_at_recall,
    hard_negative_rate,
    min_clips_for_rate,
    pooled_fire_rate,
    pr_curve,
    recall_at_fpr,
    reduce_clip_scores,
    roc_auc,
    roc_curve,
    rule_of_three_n,
    wilson_interval,
    worst_action,
)

__all__ = [
    "CI",
    "ActionFireRate",
    "EventLatency",
    "LatencyEvent",
    "LatencyResult",
    "OperatingPoint",
    "average_precision",
    "bootstrap_ci",
    "confusion_at_threshold",
    "detection_latency",
    "empirical_quantile",
    "fpr_at_recall",
    "hard_negative_rate",
    "min_clips_for_rate",
    "pooled_fire_rate",
    "pr_curve",
    "recall_at_fpr",
    "reduce_clip_scores",
    "roc_auc",
    "roc_curve",
    "rule_of_three_n",
    "wilson_interval",
    "worst_action",
]
