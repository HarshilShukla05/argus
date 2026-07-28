"""Tests for argus.eval.report.

The point of the report is that a bad model cannot look good in it. These tests
assert exactly that: a detector that fires on every handshake must produce a
NO-SHIP verdict, a visible FAIL line, and a non-zero exit code -- and a report
run on too little data must say so rather than quietly passing.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from argus.eval import metrics as M
from argus.eval.report import Targets, build_report, main


# --------------------------------------------------------------------------
# Fixtures: two synthetic detectors with known behaviour
# --------------------------------------------------------------------------
def _good_fight_set(n: int = 400, seed: int = 0):
    """A detector that separates fights from non-fights almost perfectly."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    s = np.r_[rng.uniform(0.0, 0.20, n // 2), rng.uniform(0.80, 1.0, n // 2)]
    return y, s


def _blind_fight_set(n: int = 400, seed: int = 0):
    """A detector with no signal at all: scores are independent of the label."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    return y, rng.uniform(0, 1, n)


def _latency_events(n_detected: int, n_censored: int, latency_s: float = 0.2):
    """Ground-truth events, some detected at a fixed latency, some never."""
    t = np.arange(60) * 0.1
    onset = 1.0
    fire_idx = int(round((onset + latency_s) / 0.1))
    fast = np.r_[np.zeros(fire_idx), np.ones(60 - fire_idx)]
    events = [
        M.LatencyEvent(onset, t, fast, f"det_{i}") for i in range(n_detected)
    ] + [
        M.LatencyEvent(onset, t, np.zeros(60), f"miss_{i}") for i in range(n_censored)
    ]
    return events


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------
def test_a_detector_that_fires_on_handshakes_is_no_ship():
    y, s = _good_fight_set()
    rep = build_report(
        y, s,
        scores_by_action={
            "hug": np.zeros(400),
            "handshake": np.r_[np.ones(80), np.zeros(320)],  # 20% fire rate
        },
        n_boot=200,
    )
    assert rep.verdict == "NO-SHIP"
    hn = [g for g in rep.gates if "hard-negative" in g.name][0]
    assert hn.status == "FAIL"
    assert hn.value == pytest.approx(0.20)
    text = rep.to_text()
    assert "NO-SHIP" in text
    assert "handshake" in text
    # The failure must be in the banner, not buried in a table further down.
    assert "FAIL" in text.split("-- DATA")[0]


def test_a_catastrophic_action_is_not_hidden_by_a_clean_average():
    # 1 action at 100%, 9 actions at 0%. Pooled reads 10%; the gate must read
    # 100% because it grades the worst action.
    actions = {"handshake": np.ones(20)}
    actions.update({f"clean_{i}": np.zeros(20) for i in range(9)})
    y, s = _good_fight_set()
    rep = build_report(y, s, scores_by_action=actions, n_boot=200)
    hn = [g for g in rep.gates if "hard-negative" in g.name][0]
    assert hn.value == 1.0
    assert rep.hard_negatives["worst_action"] == "handshake"
    # The pooled number is still shown, but explicitly as not-a-gate.
    assert rep.hard_negatives["pooled"]["rate"] == pytest.approx(0.10)
    assert "not a gate" in rep.to_text()
    # Worst action sorts to the top of the table.
    assert rep.hard_negatives["actions"][0]["action"] == "handshake"


def test_a_blind_detector_fails_the_recall_gate():
    y, s = _blind_fight_set()
    rep = build_report(y, s, n_boot=200)
    recall_gate = [g for g in rep.gates if g.name.startswith("recall")][0]
    assert recall_gate.status == "FAIL"
    assert recall_gate.value < 0.2  # chance-level at a 3% FPR budget
    assert rep.verdict == "NO-SHIP"


def test_a_good_detector_on_ample_data_can_pass():
    # The sample sizes here are not arbitrary: 400 clips per action is what it
    # takes for a clean run to clear the 1% Wilson bound, and 60 latency events
    # is what it takes to clear the 8% censoring bound. A SHIP verdict is
    # reachable, but only with enough data to justify it.
    y, s = _good_fight_set(n=600)
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(400), "handshake": np.zeros(400)},
        latency_events=_latency_events(60, 0, latency_s=0.1),
        n_boot=300,
    )
    assert rep.verdict == "SHIP", rep.to_text()
    assert all(g.status == "PASS" for g in rep.gates)


def test_a_clean_run_on_too_few_latency_events_cannot_ship():
    # Same detector, 40 events instead of 60. Nothing was censored, but 0/40
    # only bounds the censoring rate at 8.8%, above the 8% target.
    y, s = _good_fight_set(n=600)
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(400), "handshake": np.zeros(400)},
        latency_events=_latency_events(40, 0, latency_s=0.1),
        n_boot=300,
    )
    cens = [g for g in rep.gates if "censoring" in g.name][0]
    assert cens.value == 0.0
    assert cens.status == "INCONCLUSIVE"
    assert rep.verdict == "INCONCLUSIVE"


def test_missing_hard_negatives_are_reported_as_unmeasured_not_passed():
    y, s = _good_fight_set()
    rep = build_report(y, s, n_boot=200)
    hn = [g for g in rep.gates if "hard-negative" in g.name][0]
    assert hn.status == "UNMEASURABLE"
    assert rep.verdict != "SHIP"
    assert any("NOT be evaluated" in w or "NOT evaluated" in w for w in rep.warnings)


def test_underpowered_hard_negative_set_cannot_pass():
    # 20 clean clips per action. 0/20 fires is consistent with a 16% rate.
    y, s = _good_fight_set()
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(20), "handshake": np.zeros(20)},
        n_boot=200,
    )
    hn = [g for g in rep.gates if "hard-negative" in g.name][0]
    assert hn.value == 0.0          # observed rate is perfect
    assert hn.status == "INCONCLUSIVE"  # but we have not measured it
    assert rep.verdict != "SHIP"
    assert any("UNDERPOWERED" in w for w in rep.warnings)
    assert any("rule of three" in w for w in rep.warnings)


def test_censored_strikes_are_visible_in_the_latency_section():
    y, s = _good_fight_set()
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(400)},
        latency_events=_latency_events(10, 10, latency_s=0.1),
        n_boot=200,
    )
    assert rep.latency["n_censored"] == 10
    assert rep.latency["censoring_rate"] == pytest.approx(0.5)
    cens = [g for g in rep.gates if "censoring" in g.name][0]
    assert cens.status == "FAIL"
    text = rep.to_text()
    assert "never fired 10" in text
    assert "inf (not detected)" in text  # p90 is unbounded and says so


def test_latency_gate_fails_on_a_slow_detector():
    y, s = _good_fight_set()
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(400)},
        latency_events=_latency_events(40, 0, latency_s=1.0),
        n_boot=200,
    )
    med = [g for g in rep.gates if g.name.startswith("median")][0]
    assert med.status == "FAIL"
    assert med.value == pytest.approx(1.0, abs=1e-6)


def test_no_bootstrap_can_never_grade_a_pass():
    y, s = _good_fight_set(n=600)
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.zeros(400)},
        latency_events=_latency_events(40, 0, latency_s=0.1),
        bootstrap=False,
    )
    recall_gate = [g for g in rep.gates if g.name.startswith("recall")][0]
    assert recall_gate.status == "INCONCLUSIVE"
    assert rep.verdict != "SHIP"


def test_custom_targets_are_respected():
    y, s = _good_fight_set()
    strict = build_report(
        y, s, scores_by_action={"hug": np.r_[np.ones(4), np.zeros(396)]},
        targets=Targets(max_hard_negative_rate=0.005), n_boot=200,
    )
    lax = build_report(
        y, s, scores_by_action={"hug": np.r_[np.ones(4), np.zeros(396)]},
        targets=Targets(max_hard_negative_rate=0.05), n_boot=200,
    )
    hn_strict = [g for g in strict.gates if "hard-negative" in g.name][0]
    hn_lax = [g for g in lax.gates if "hard-negative" in g.name][0]
    assert hn_strict.status == "FAIL"        # 1% observed vs 0.5% target
    assert hn_lax.status in ("PASS", "INCONCLUSIVE")


def test_build_report_requires_something_to_evaluate():
    with pytest.raises(ValueError, match="at least one of"):
        build_report()


def test_single_class_fight_set_warns_and_does_not_pass():
    y = np.ones(50, int)
    s = np.linspace(0.5, 1.0, 50)
    rep = build_report(y, s, n_boot=100)
    assert any("undefined" in w for w in rep.warnings)
    assert rep.verdict != "SHIP"


# --------------------------------------------------------------------------
# Serialisation and CLI
# --------------------------------------------------------------------------
def test_report_json_round_trips_and_carries_the_verdict():
    y, s = _good_fight_set()
    rep = build_report(
        y, s,
        scores_by_action={"hug": np.r_[np.ones(40), np.zeros(360)]},
        latency_events=_latency_events(5, 5),
        n_boot=100,
    )
    d = json.loads(rep.to_json())
    assert d["verdict"] == rep.verdict == "NO-SHIP"
    assert d["schema_version"] == 1
    assert {g["name"] for g in d["gates"]} == {g.name for g in rep.gates}
    assert d["hard_negatives"]["actions"][0]["action"] == "hug"
    assert d["latency"]["n_censored"] == 5


def test_report_text_never_prints_a_bare_zero_for_an_undefined_number():
    rep = build_report(scores_by_action={"hug": []}, n_boot=50)
    text = rep.to_text()
    assert "undef" in text  # the rate for an action with no clips
    assert rep.verdict != "SHIP"


def test_cli_exit_code_is_nonzero_on_a_failing_model(tmp_path, capsys):
    y, s = _good_fight_set()
    payload = {
        "dataset": "unit-test",
        "y_true": y.tolist(),
        "y_score": s.tolist(),
        "hard_negatives": {"handshake": ([1.0] * 10) + ([0.0] * 10)},
        "latency_events": [
            {
                "event_id": "c0",
                "onset_t": 1.0,
                "t": (np.arange(60) * 0.1).tolist(),
                "score": np.r_[np.zeros(12), np.ones(48)].tolist(),
            }
        ],
    }
    pred = tmp_path / "preds.json"
    pred.write_text(json.dumps(payload))
    out_json = tmp_path / "sub" / "report.json"

    code = main([str(pred), "--json", str(out_json), "--n-boot", "100"])
    assert code == 1  # NO-SHIP must be a non-zero exit so CI can block on it

    printed = capsys.readouterr().out
    assert "NO-SHIP" in printed
    assert "handshake" in printed
    written = json.loads(out_json.read_text())
    assert written["verdict"] == "NO-SHIP"
    assert written["data_summary"]["dataset"] == "unit-test"


def test_cli_rejects_labels_without_scores(tmp_path):
    pred = tmp_path / "bad.json"
    pred.write_text(json.dumps({"y_true": [0, 1]}))
    with pytest.raises(ValueError, match="must be supplied together"):
        main([str(pred)])


def test_cli_forwards_sustain_options(tmp_path, capsys):
    # A single-sample blip must not count as a detection under a 3-sample
    # sustain requirement.
    score = np.zeros(60)
    score[12] = 1.0
    payload = {
        "latency_events": [
            {"event_id": "blip", "onset_t": 1.0,
             "t": (np.arange(60) * 0.1).tolist(), "score": score.tolist()}
        ]
    }
    pred = tmp_path / "p.json"
    pred.write_text(json.dumps(payload))
    out = tmp_path / "r.json"
    main([str(pred), "--min-sustain-samples", "3", "--json", str(out), "--n-boot", "50"])
    capsys.readouterr()
    assert json.loads(out.read_text())["latency"]["n_censored"] == 1


def test_json_is_parseable_with_infinite_latency(tmp_path):
    y, s = _good_fight_set()
    rep = build_report(y, s, latency_events=_latency_events(0, 5), n_boot=50)
    assert math.isinf(rep.latency["median_s"])
    d = json.loads(rep.to_json())
    assert d["latency"]["median_s"] == float("inf")
