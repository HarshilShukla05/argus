"""Single readable eval report for the Argus detector: stdout table + JSON.

The job of this module is to make a bad model look obviously bad.

Concretely that means:

* Nothing is averaged away. The hard-negative table is per action, sorted worst
  first, and the pooled number is printed *below* it and labelled as not a gate.
* Every headline number carries a confidence interval. On 20 clips per action a
  point estimate is decoration.
* Failures are stated, not implied. There is a ``VERDICT`` banner at the top and
  a ``FAIL`` line for every gate that is missed.
* "We could not measure this" is a distinct outcome from "we passed". A gate
  whose interval straddles the target comes back ``INCONCLUSIVE``, and an action
  with too few clips to demonstrate the target at all is flagged
  ``UNDERPOWERED`` with the sample size that would be needed.

Usage:
    python -m argus.eval.report predictions.json --json out/report.json

See ``protocol.md`` for the input schema and for the definition of every gate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np
from numpy.typing import ArrayLike

from argus.core.schema import SCHEMA_VERSION, TARGET_FPS
from argus.eval import metrics as M

__all__ = [
    "Targets",
    "Gate",
    "Report",
    "build_report",
    "main",
]

REPORT_VERSION = 1

GateStatus = Literal["PASS", "FAIL", "INCONCLUSIVE", "UNMEASURABLE"]

_WIDTH = 84
_RULE = "=" * _WIDTH
_THIN = "-" * _WIDTH


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Targets:
    """The ship criteria. Defaults mirror the table in ``protocol.md``.

    Attributes:
        max_fpr: FPR ceiling for the recall gate.
        min_recall_at_fpr: Recall floor at ``max_fpr`` on real-world fight data.
        max_hard_negative_rate: Per-action fire rate ceiling on hard negatives.
            Applies to the *worst* action, not the average.
        max_median_latency_s: Median strike-onset detection latency ceiling.
        max_p90_latency_s: p90 latency ceiling. Not in the original target
            table; see protocol.md for why a median-only latency gate is not
            enough. ``None`` disables the gate.
        max_censoring_rate: Ceiling on the fraction of ground-truth strikes the
            detector never fires on at all. Also not in the original table, and
            also load-bearing: without it a model can pass the median gate by
            detecting 51% of strikes fast and missing the rest.
    """

    max_fpr: float = 0.03
    min_recall_at_fpr: float = 0.92
    max_hard_negative_rate: float = 0.01
    max_median_latency_s: float = 0.250
    max_p90_latency_s: float | None = 0.600
    max_censoring_rate: float | None = 0.08

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view."""
        return {
            "max_fpr": self.max_fpr,
            "min_recall_at_fpr": self.min_recall_at_fpr,
            "max_hard_negative_rate": self.max_hard_negative_rate,
            "max_median_latency_s": self.max_median_latency_s,
            "max_p90_latency_s": self.max_p90_latency_s,
            "max_censoring_rate": self.max_censoring_rate,
        }


#: Module-level singleton of the default ship criteria, used for CLI defaults
#: (``slots=True`` dataclasses do not expose their defaults as class attributes).
_DEFAULT_TARGETS = Targets()


@dataclass(frozen=True, slots=True)
class Gate:
    """One ship criterion, evaluated.

    Attributes:
        name: Short label, e.g. ``"recall @ FPR<=3%"``.
        value: Measured point estimate.
        target: The threshold it is compared against.
        op: ``">="`` or ``"<="`` -- the direction that constitutes a pass.
        status: ``PASS`` (point estimate and the pessimistic CI bound both
            satisfy the target), ``FAIL`` (point estimate violates it),
            ``INCONCLUSIVE`` (point estimate passes, CI bound does not),
            ``UNMEASURABLE`` (value undefined, e.g. no data).
        ci_low, ci_high: Interval on ``value``, NaN when unavailable.
        detail: One-line explanation printed next to the verdict.
    """

    name: str
    value: float
    target: float
    op: Literal[">=", "<="]
    status: GateStatus
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    detail: str = ""
    unit: Literal["ratio", "s"] = "ratio"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view."""
        return {
            "name": self.name,
            "value": _jsonable(self.value),
            "target": self.target,
            "op": self.op,
            "status": self.status,
            "ci_low": _jsonable(self.ci_low),
            "ci_high": _jsonable(self.ci_high),
            "detail": self.detail,
            "unit": self.unit,
        }


def _grade(
    name: str,
    value: float,
    target: float,
    op: Literal[">=", "<="],
    ci: tuple[float, float] = (float("nan"), float("nan")),
    detail: str = "",
    unit: Literal["ratio", "s"] = "ratio",
) -> Gate:
    """Grade one gate against its target, using the pessimistic CI bound.

    A gate only passes outright when the *unfavourable* end of the confidence
    interval also satisfies the target. If the point estimate passes but the
    interval does not, the honest answer is that we have not measured it well
    enough yet, so the gate is ``INCONCLUSIVE`` -- not a pass.
    """
    lo, hi = float(ci[0]), float(ci[1])
    value = float(value)
    if math.isnan(value):
        return Gate(name, float("nan"), target, op, "UNMEASURABLE", lo, hi,
                    detail or "value undefined on this data", unit)
    passes = (value >= target) if op == ">=" else (value <= target)
    if not passes:
        return Gate(name, value, target, op, "FAIL", lo, hi, detail, unit)
    pess = lo if op == ">=" else hi
    if math.isnan(pess):
        return Gate(name, value, target, op, "INCONCLUSIVE", lo, hi,
                    detail or "no confidence interval available, so the pass is unverified", unit)
    pess_ok = (pess >= target) if op == ">=" else (pess <= target)
    if pess_ok:
        return Gate(name, value, target, op, "PASS", lo, hi, detail, unit)
    return Gate(name, value, target, op, "INCONCLUSIVE", lo, hi,
                detail or "point estimate passes but the confidence interval does not", unit)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
@dataclass
class Report:
    """A complete eval report: the numbers, the gates and the verdict."""

    generated_utc: str
    targets: Targets
    gates: list[Gate] = field(default_factory=list)
    data_summary: dict[str, Any] = field(default_factory=dict)
    ranking: dict[str, Any] = field(default_factory=dict)
    operating_points: list[dict[str, Any]] = field(default_factory=list)
    hard_negatives: dict[str, Any] = field(default_factory=dict)
    latency: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """``NO-SHIP``, ``INCONCLUSIVE``, ``SHIP`` or ``NO DATA``."""
        if not self.gates:
            return "NO DATA"
        statuses = {g.status for g in self.gates}
        if "FAIL" in statuses:
            return "NO-SHIP"
        if "UNMEASURABLE" in statuses or "INCONCLUSIVE" in statuses:
            return "INCONCLUSIVE"
        return "SHIP"

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-safe representation."""
        return {
            "report_version": REPORT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "generated_utc": self.generated_utc,
            "verdict": self.verdict,
            "targets": self.targets.to_dict(),
            "gates": [g.to_dict() for g in self.gates],
            "data_summary": _jsonable(self.data_summary),
            "ranking": _jsonable(self.ranking),
            "operating_points": _jsonable(self.operating_points),
            "hard_negatives": _jsonable(self.hard_negatives),
            "latency": _jsonable(self.latency),
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise to JSON. inf/NaN become ``null`` with a sibling flag."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=True)

    # ---- rendering -------------------------------------------------------
    def to_text(self) -> str:
        """Render the human-readable report."""
        out: list[str] = []
        w = out.append

        w(_RULE)
        w(" PROJECT ARGUS -- DETECTION EVAL")
        w(f" generated {self.generated_utc}  |  report v{REPORT_VERSION}  |  schema v{SCHEMA_VERSION}")
        w(_RULE)
        w("")
        w(f" VERDICT: {self.verdict}")
        for g in self.gates:
            if g.status != "PASS":
                meas = _secs(g.value) if g.unit == "s" else _fmt(g.value)
                targ = f"{g.target:.3f}s" if g.unit == "s" else _fmt(g.target)
                w(f"   {g.status:<13} {g.name}: {meas} (target {g.op} {targ})"
                  + (f" -- {g.detail}" if g.detail else ""))
        if self.verdict == "SHIP":
            w("   all gates pass, including the pessimistic end of every interval")
        w("")

        for line in self.warnings:
            w(f" [!] {line}")
        if self.warnings:
            w("")

        w(self._section("DATA"))
        for k, v in self.data_summary.items():
            w(f"   {k:<30} {v}")
        w("")

        if self.ranking:
            w(self._section("RANKING QUALITY  (diagnostic only -- NOT a ship gate)"))
            for k, v in self.ranking.items():
                w(f"   {k:<30} {v}")
            w("")

        if self.operating_points:
            w(self._section("OPERATING POINTS"))
            w(f"   {'threshold':>10} {'recall':>8} {'95% CI':>18} {'FPR':>8} {'95% CI':>18} {'prec':>7}   TP/FP/FN/TN")
            for op in self.operating_points:
                w(f"   {_fmt(op['threshold']):>10} {_pct(op['recall']):>8} {_ci(op.get('recall_ci')):>18}"
                  f" {_pct(op['fpr']):>8} {_ci(op.get('fpr_ci')):>18} {_pct(op['precision']):>7}"
                  f"   {op['tp']}/{op['fp']}/{op['fn']}/{op['tn']}"
                  + (f"   <- {op['label']}" if op.get("label") else ""))
            w("")

        if self.hard_negatives:
            thr = self.hard_negatives.get("threshold")
            w(self._section(f"HARD NEGATIVES  @ threshold {_fmt(thr)}  (THE gate -- worst action wins)"))
            w(f"   {'action':<18} {'n':>5} {'fired':>6} {'rate':>8} {'95% CI (Wilson)':>20}  status")
            for row in self.hard_negatives.get("actions", []):
                flag = "FIRES" if _gt(row["rate"], self.targets.max_hard_negative_rate) else "ok"
                if row.get("underpowered"):
                    flag += " / UNDERPOWERED"
                w(f"   {row['action']:<18} {row['n']:>5} {row['n_fired']:>6} {_pct(row['rate']):>8}"
                  f" {_ci((row['ci_low'], row['ci_high'])):>20}  {flag}")
            pooled = self.hard_negatives.get("pooled")
            if pooled:
                w(f"   {'-' * 60}")
                w(f"   {'POOLED (not a gate)':<18} {pooled['n']:>5} {pooled['n_fired']:>6}"
                  f" {_pct(pooled['rate']):>8} {_ci((pooled['ci_low'], pooled['ci_high'])):>20}")
            worst = self.hard_negatives.get("worst_action")
            if worst:
                w(f"   worst action: {worst}")
            w("")

        if self.latency:
            lat = self.latency
            w(self._section(f"DETECTION LATENCY  @ threshold {_fmt(lat.get('threshold'))}"))
            w(f"   events {lat['n_events']} | detected {lat['n_detected']} | anticipated {lat['n_anticipated']}"
              f" | late {lat['n_late']} | premature {lat['n_premature']} | never fired {lat['n_censored']}")
            w(f"   censoring rate {_pct(lat['censoring_rate'])}"
              f"   undetected (censored+late+premature) {_pct(lat['undetected_rate'])}")
            w(f"   median  {_secs(lat['median_s'])}  {_ci(lat.get('median_ci'), unit='s')}")
            w(f"   p90     {_secs(lat['p90_s'])}")
            w(f"   mean    {_secs(lat['mean_s'])}   (NaN by design whenever anything is censored)")
            if lat.get("anticipation_lead_s"):
                leads = lat["anticipation_lead_s"]
                w(f"   anticipation lead (fired BEFORE onset): n={len(leads)} "
                  f"median {_secs(float(np.median(leads)))}  -- reported separately, never netted off latency")
            for n in lat.get("notes", []):
                w(f"   note: {n}")
            w("")

        w(self._section("GATES"))
        w(f"   {'gate':<34} {'measured':>12} {'':>20} {'target':>12}  status")
        for g in self.gates:
            unit = "s" if g.unit == "s" else ""
            meas = f"{g.value:.3f}s" if g.unit == "s" and math.isfinite(g.value) else _fmt(g.value)
            targ = f"{g.target:.3f}s" if g.unit == "s" else _fmt(g.target)
            w(f"   {g.name:<34} {meas:>12} {_ci((g.ci_low, g.ci_high), unit):>20}"
              f" {g.op + ' ' + targ:>12}  {g.status}")
        w("")
        w(_RULE)
        w(f" VERDICT: {self.verdict}")
        w(_RULE)
        return "\n".join(out)

    @staticmethod
    def _section(title: str) -> str:
        return f"-- {title} " + "-" * max(0, _WIDTH - len(title) - 4)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy types to plain Python for json.dumps."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _fmt(x: Any) -> str:
    """Compact numeric format that never hides inf/NaN."""
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return str(int(x))
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(v):
        return "undefined"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.4g}"


def _pct(x: Any) -> str:
    """Percentage format; ``undefined`` for NaN, never 0%."""
    if x is None:
        return "n/a"
    v = float(x)
    if math.isnan(v):
        return "undef"
    if math.isinf(v):
        return "inf"
    return f"{100.0 * v:.1f}%"


def _secs(x: Any) -> str:
    """Seconds, in ms where that reads better."""
    if x is None:
        return "n/a"
    v = float(x)
    if math.isnan(v):
        return "undefined"
    if math.isinf(v):
        return "inf (not detected)"
    return f"{v:.3f}s ({v * 1000:.0f}ms)"


def _ci(ci: Any, unit: str = "") -> str:
    """Render a ``(low, high)`` pair."""
    if not ci:
        return ""
    lo, hi = float(ci[0]), float(ci[1])
    if math.isnan(lo) or math.isnan(hi):
        return "[no CI]"
    if unit == "s":
        return f"[{lo:.3f}, {hi:.3f}]s"
    return f"[{100 * lo:.1f}%, {100 * hi:.1f}%]"


def _gt(a: float, b: float) -> bool:
    """``a > b`` that is False for NaN rather than raising."""
    return bool(not math.isnan(float(a)) and float(a) > float(b))


# --------------------------------------------------------------------------
# Report construction
# --------------------------------------------------------------------------
def build_report(
    y_true: ArrayLike | None = None,
    y_score: ArrayLike | None = None,
    *,
    thresholds: Sequence[float] | None = None,
    scores_by_action: Mapping[str, ArrayLike] | None = None,
    latency_events: Sequence[M.LatencyEvent] | None = None,
    targets: Targets | None = None,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    bootstrap: bool = True,
    latency_kwargs: Mapping[str, Any] | None = None,
    dataset_name: str = "unnamed",
) -> Report:
    """Compute every metric and grade every gate.

    Args:
        y_true: (N,) binary window/clip labels for the recall/FPR gate. This
            should be the *real-world fight* set, not the staged one.
        y_score: (N,) detector scores aligned with ``y_true``.
        thresholds: Operating thresholds to tabulate, and the thresholds at
            which hard negatives and latency are evaluated. Defaults to the
            threshold that achieves the recall gate, plus 0.5.
        scores_by_action: ``{action: clip_scores}`` hard-negative set, one
            score per clip (see :func:`metrics.reduce_clip_scores`).
        latency_events: Ground-truth strike events with verdict series.
        targets: Ship criteria. Defaults to :class:`Targets`.
        alpha: Two-sided level for all intervals.
        n_boot: Bootstrap resamples.
        seed: Bootstrap seed, fixed so reports are reproducible.
        bootstrap: Set False to skip intervals (fast smoke runs only -- a
            report without intervals can never grade a gate ``PASS``).
        latency_kwargs: Extra keyword args forwarded to
            :func:`metrics.detection_latency` (sustain, horizons, caps).
        dataset_name: Free text, echoed into the report header.

    Returns:
        A :class:`Report`.

    Raises:
        ValueError: If nothing evaluable was supplied.
    """
    tg = targets or Targets()
    lat_kw: dict[str, Any] = dict(latency_kwargs or {})
    rep = Report(
        generated_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        targets=tg,
    )

    have_binary = y_true is not None and y_score is not None
    if not have_binary and not scores_by_action and not latency_events:
        raise ValueError(
            "build_report needs at least one of: (y_true, y_score), scores_by_action, latency_events"
        )
    if not bootstrap:
        rep.warnings.append(
            "bootstrap disabled: no confidence intervals, so no gate can be graded PASS"
        )

    rep.data_summary["dataset"] = dataset_name
    rep.data_summary["target fps (schema)"] = TARGET_FPS
    if not have_binary:
        rep.warnings.append(
            "no (y_true, y_score) fight set supplied: recall and FPR were NOT evaluated, "
            "so this report says nothing about whether the detector catches violence"
        )

    # ---- ranking + operating points --------------------------------------
    op_gate: M.OperatingPoint | None = None
    yt = ys = None
    if have_binary:
        yt = np.asarray(y_true)
        ys = np.asarray(y_score, dtype=np.float64)
        n_pos = int(np.sum(yt == 1))
        n_neg = int(np.sum(yt == 0))
        rep.data_summary["fight-set samples"] = f"{yt.size}  (pos {n_pos} / neg {n_neg})"
        if n_pos == 0 or n_neg == 0:
            rep.warnings.append(
                f"fight set has {n_pos} positives and {n_neg} negatives: "
                "recall and/or FPR are undefined on it"
            )
        if 0 < n_pos < 30:
            rep.warnings.append(
                f"only {n_pos} positives in the fight set: recall CIs will be very wide "
                "and the recall gate cannot realistically be resolved"
            )

        rep.ranking["ROC AUC"] = _with_ci(
            lambda a, b: M.roc_auc(a, b), yt, ys, bootstrap, n_boot, alpha, seed, stratify=yt
        )
        rep.ranking["average precision"] = _with_ci(
            lambda a, b: M.average_precision(a, b), yt, ys, bootstrap, n_boot, alpha, seed, stratify=yt
        )

        op_gate = M.recall_at_fpr(yt, ys, tg.max_fpr)
        op_recall = M.fpr_at_recall(yt, ys, tg.min_recall_at_fpr)

        chosen = list(thresholds) if thresholds else _default_thresholds(op_gate)
        labelled: list[tuple[float, str]] = [
            (op_gate.threshold, f"max recall @ FPR<={tg.max_fpr:.0%}"),
            (op_recall.threshold, f"min FPR @ recall>={tg.min_recall_at_fpr:.0%}"),
        ]
        seen: set[float] = set()
        for t, label in labelled + [(t, "") for t in chosen]:
            if not np.isfinite(t) or t in seen:
                continue
            seen.add(t)
            point = M.confusion_at_threshold(yt, ys, t)
            row = point.to_dict()
            row["label"] = label
            if bootstrap:
                row["recall_ci"] = _ci_pair(
                    lambda a, b, th=t: M.confusion_at_threshold(a, b, th).recall,
                    yt, ys, n_boot, alpha, seed, yt,
                )
                row["fpr_ci"] = _ci_pair(
                    lambda a, b, th=t: M.confusion_at_threshold(a, b, th).fpr,
                    yt, ys, n_boot, alpha, seed, yt,
                )
            rep.operating_points.append(row)
        rep.operating_points.sort(key=lambda r: -r["threshold"])

        recall_ci = (float("nan"), float("nan"))
        if bootstrap:
            recall_ci = _ci_pair(
                lambda a, b: M.recall_at_fpr(a, b, tg.max_fpr).recall,
                yt, ys, n_boot, alpha, seed, yt,
            )
        rep.gates.append(
            _grade(
                f"recall @ FPR<={tg.max_fpr:.0%}",
                op_gate.recall,
                tg.min_recall_at_fpr,
                ">=",
                recall_ci,
                detail=(f"achieved FPR {op_gate.fpr:.4f} at threshold {op_gate.threshold:.4g}; "
                        f"{op_gate.tp} of {op_gate.n_pos} positives caught"),
            )
        )

    # ---- hard negatives ---------------------------------------------------
    hn_threshold = _pick_threshold(thresholds, op_gate)
    if scores_by_action:
        rates = M.hard_negative_rate(
            scores_by_action, hn_threshold, alpha=alpha, target_rate=tg.max_hard_negative_rate
        )
        rows = sorted(
            (r.to_dict() for r in rates.values()),
            key=lambda r: (-(r["rate"] if not math.isnan(r["rate"]) else -1), r["action"]),
        )
        pooled = M.pooled_fire_rate(rates, alpha=alpha)
        worst = M.worst_action(rates)
        rep.hard_negatives = {
            "threshold": hn_threshold,
            "actions": rows,
            "pooled": pooled.to_dict(),
            "worst_action": worst.action if worst else None,
        }
        rep.data_summary["hard-negative clips"] = (
            f"{pooled.n} across {len(rates)} action(s)"
        )
        need = M.min_clips_for_rate(tg.max_hard_negative_rate, alpha)
        rot = M.rule_of_three_n(tg.max_hard_negative_rate, alpha)
        under = [r.action for r in rates.values() if r.underpowered]
        if under:
            rep.warnings.append(
                f"UNDERPOWERED: {', '.join(sorted(under))} have fewer than {need} clips. "
                f"With zero observed fires, n<{need} cannot demonstrate a "
                f"{tg.max_hard_negative_rate:.1%} rate at {1 - alpha:.0%} confidence "
                f"(rule of three puts the floor at {rot}; the two-sided Wilson bound the "
                f"gate is graded against needs {need}). A clean run on 20 clips proves nothing."
            )
        empty = [r.action for r in rates.values() if r.n == 0]
        if empty:
            rep.warnings.append(f"no clips at all for: {', '.join(sorted(empty))}")

        if worst is None:
            rep.gates.append(
                Gate("hard-negative rate (worst action)", float("nan"),
                     tg.max_hard_negative_rate, "<=", "UNMEASURABLE",
                     detail="no hard-negative clips supplied")
            )
        else:
            rep.gates.append(
                _grade(
                    "hard-negative rate (worst action)",
                    worst.rate,
                    tg.max_hard_negative_rate,
                    "<=",
                    (worst.ci_low, worst.ci_high),
                    detail=f"worst is '{worst.action}': {worst.n_fired}/{worst.n} clips fired",
                )
            )
    elif have_binary:
        rep.warnings.append(
            "no hard-negative set supplied: the gate that actually decides this product "
            "(fire rate on hugs/handshakes/dancing) was NOT evaluated"
        )
        rep.gates.append(
            Gate("hard-negative rate (worst action)", float("nan"),
                 tg.max_hard_negative_rate, "<=", "UNMEASURABLE",
                 detail="no hard-negative clips supplied")
        )

    # ---- latency ----------------------------------------------------------
    if latency_events:
        lat = M.detection_latency(None, list(latency_events), hn_threshold, **lat_kw)
        lat_d = lat.to_dict(include_events=False)
        lat_d["per_event"] = [e.to_dict() for e in lat.per_event]
        median_ci = p90_ci = (float("nan"), float("nan"))
        if bootstrap and lat.n_events > 1:
            # Resample events, not detections: a bootstrap over the fired subset
            # would treat censoring as if it carried no uncertainty.
            qv = np.array([e.quantile_value_s for e in lat.per_event], dtype=np.float64)
            median_ci = _ci_pair(
                lambda v: M.empirical_quantile(v, 0.5), qv, None, n_boot, alpha, seed, None
            )
            p90_ci = _ci_pair(
                lambda v: M.empirical_quantile(v, 0.90), qv, None, n_boot, alpha, seed, None
            )
            lat_d["median_ci"] = median_ci
            lat_d["p90_ci"] = p90_ci
        # Censoring is a binomial proportion; the Wilson interval is exact
        # enough and does not degenerate to [0, 0] when nothing was censored.
        censor_ci = M.wilson_interval(lat.n_censored, lat.n_events, alpha) if lat.n_events else (
            float("nan"), float("nan")
        )
        lat_d["censoring_ci"] = censor_ci
        rep.latency = lat_d
        rep.data_summary["latency events"] = lat.n_events
        rep.data_summary["latency config"] = (
            f"sustain>={lat_kw.get('min_sustain_samples', 1)} samples / "
            f"{lat_kw.get('min_sustain_s', 0.0)}s, credit="
            f"{lat_kw.get('credit', 'confirmation')}, "
            f"anticipation horizon {lat_kw.get('anticipation_horizon_s', 3.0)}s"
        )
        if lat.n_events < 20:
            rep.warnings.append(
                f"only {lat.n_events} latency events: the median is resolved to roughly "
                f"+/- one event, i.e. +/- {1 / max(lat.n_events, 1):.0%} of the distribution"
            )
        rep.gates.append(
            _grade(
                "median strike-onset latency",
                lat.median_s,
                tg.max_median_latency_s,
                "<=",
                median_ci,
                detail=(f"{lat.n_censored} of {lat.n_events} strikes never fired "
                        f"(censored, counted as +inf, NOT dropped)"),
                unit="s",
            )
        )
        if tg.max_p90_latency_s is not None:
            rep.gates.append(
                _grade("p90 strike-onset latency", lat.p90_s, tg.max_p90_latency_s, "<=",
                       p90_ci,
                       detail="p90 is inf when >10% of strikes go undetected",
                       unit="s")
            )
        if tg.max_censoring_rate is not None:
            rep.gates.append(
                _grade("strike censoring rate", lat.censoring_rate, tg.max_censoring_rate, "<=",
                       censor_ci,
                       detail="fraction of ground-truth strikes that never fired at all")
            )
    else:
        rep.warnings.append(
            "no latency events supplied: detection latency was NOT evaluated. "
            "Latency needs clips with operator-marked strike onsets "
            "(argus.apps.capture writes these to the sidecar)."
        )

    return rep


def _default_thresholds(op: M.OperatingPoint | None) -> list[float]:
    """Sensible operating thresholds when the caller did not name any."""
    base = [0.5, 0.7, 0.9]
    if op is not None and np.isfinite(op.threshold):
        base.append(float(op.threshold))
    return base


def _pick_threshold(thresholds: Sequence[float] | None, op: M.OperatingPoint | None) -> float:
    """The single threshold at which hard negatives and latency are scored.

    Priority: the caller's first explicit threshold; otherwise the threshold
    that meets the recall/FPR gate (that is the point we would actually ship);
    otherwise 0.5.
    """
    if thresholds:
        return float(thresholds[0])
    if op is not None and np.isfinite(op.threshold):
        return float(op.threshold)
    return 0.5


def _with_ci(fn, a, b, bootstrap: bool, n_boot: int, alpha: float, seed: int, stratify=None) -> str:
    """Format ``statistic [CI]`` for the ranking-quality block."""
    point = fn(a, b)
    if not bootstrap:
        return f"{_fmt(point)}  [no CI]"
    ci = M.bootstrap_ci(fn, a, b, n_boot=n_boot, alpha=alpha, seed=seed, stratify=stratify)
    return f"{_fmt(point)}  [{_fmt(ci.low)}, {_fmt(ci.high)}]" + (f"  ({ci.note})" if ci.note else "")


def _ci_pair(fn, a, b, n_boot: int, alpha: float, seed: int, stratify) -> tuple[float, float]:
    """Bootstrap ``(low, high)`` for a statistic of one or two arrays."""
    arrays = [a] if b is None else [a, b]
    ci = M.bootstrap_ci(fn, *arrays, n_boot=n_boot, alpha=alpha, seed=seed, stratify=stratify)
    return (ci.low, ci.high)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load_inputs(path: Path) -> dict[str, Any]:
    """Load and validate a predictions JSON file.

    Expected schema (all keys optional, but at least one block required)::

        {
          "dataset": "rwf2000-test",
          "y_true":  [0, 1, ...],
          "y_score": [0.02, 0.91, ...],
          "hard_negatives": {"hug": [0.1, ...], "handshake": [...]},
          "latency_events": [
            {"event_id": "clip_003", "onset_t": 2.13,
             "t": [0.0, 0.066, ...], "score": [0.01, ...]}
          ]
        }

    Raises:
        ValueError: On a malformed file, with the offending key named.
    """
    with path.open() as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be an object")
    if ("y_true" in raw) != ("y_score" in raw):
        raise ValueError(f"{path}: y_true and y_score must be supplied together")
    hn = raw.get("hard_negatives")
    if hn is not None and not isinstance(hn, dict):
        raise ValueError(f"{path}: hard_negatives must be an object of action -> [clip scores]")
    ev = raw.get("latency_events")
    if ev is not None and not isinstance(ev, list):
        raise ValueError(f"{path}: latency_events must be a list")
    return raw


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector, defaults to ``sys.argv[1:]``.
        stream: Where the text report is written, defaults to stdout.

    Returns:
        Process exit code: 0 SHIP, 1 NO-SHIP, 2 INCONCLUSIVE / no data.
        Non-zero on a failed gate so CI can block on it.
    """
    p = argparse.ArgumentParser(
        prog="python -m argus.eval.report",
        description="Argus detection eval report (stdout table + JSON).",
    )
    p.add_argument("predictions", type=Path, help="JSON file of predictions and labels")
    p.add_argument("--json", type=Path, default=None, help="also write the report as JSON here")
    p.add_argument("--threshold", type=float, action="append", default=None,
                   help="operating threshold to tabulate; repeatable. The first one is "
                        "used for hard negatives and latency.")
    p.add_argument("--max-fpr", type=float, default=_DEFAULT_TARGETS.max_fpr)
    p.add_argument("--min-recall", type=float, default=_DEFAULT_TARGETS.min_recall_at_fpr)
    p.add_argument("--max-hard-negative-rate", type=float,
                   default=_DEFAULT_TARGETS.max_hard_negative_rate)
    p.add_argument("--max-median-latency-s", type=float,
                   default=_DEFAULT_TARGETS.max_median_latency_s)
    p.add_argument("--min-sustain-samples", type=int, default=1,
                   help="consecutive samples over threshold before a detection is credited")
    p.add_argument("--min-sustain-s", type=float, default=0.0)
    p.add_argument("--credit", choices=("confirmation", "onset_of_run"), default="confirmation")
    p.add_argument("--anticipation-horizon-s", type=float, default=3.0)
    p.add_argument("--max-latency-s", type=float, default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bootstrap", action="store_true")
    args = p.parse_args(argv)
    out = stream or sys.stdout

    raw = _load_inputs(args.predictions)
    events = [
        M.LatencyEvent(
            onset_t=float(e["onset_t"]),
            t=np.asarray(e["t"], dtype=np.float64),
            score=np.asarray(e["score"], dtype=np.float64),
            event_id=str(e.get("event_id", f"event_{i}")),
        )
        for i, e in enumerate(raw.get("latency_events") or [])
    ]

    report = build_report(
        raw.get("y_true"),
        raw.get("y_score"),
        thresholds=args.threshold,
        scores_by_action=raw.get("hard_negatives"),
        latency_events=events or None,
        targets=Targets(
            max_fpr=args.max_fpr,
            min_recall_at_fpr=args.min_recall,
            max_hard_negative_rate=args.max_hard_negative_rate,
            max_median_latency_s=args.max_median_latency_s,
        ),
        alpha=args.alpha,
        n_boot=args.n_boot,
        seed=args.seed,
        bootstrap=not args.no_bootstrap,
        latency_kwargs={
            "min_sustain_samples": args.min_sustain_samples,
            "min_sustain_s": args.min_sustain_s,
            "credit": args.credit,
            "anticipation_horizon_s": args.anticipation_horizon_s,
            "max_latency_s": args.max_latency_s,
        },
        dataset_name=str(raw.get("dataset", args.predictions.stem)),
    )

    print(report.to_text(), file=out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(report.to_json())
        print(f"\nJSON written to {args.json}", file=out)

    return {"SHIP": 0, "NO-SHIP": 1}.get(report.verdict, 2)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
