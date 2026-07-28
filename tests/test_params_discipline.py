"""Guards against fitting the system to its own assumptions.

Synthetic scenarios are legitimate for finding *logic* errors -- a sign flip, a
discarded branch, a biased estimator are wrong independently of any dataset. They
are not legitimate for setting *thresholds*: motion we scripted encodes our own
beliefs about how fights look, so a constant tuned until a scenario passes has
been fitted to those beliefs and validates nothing.

These tests keep that boundary visible and make it break loudly if it moves.
"""

from __future__ import annotations

import numpy as np
import pytest

from argus.apps.scenarios import SCENARIOS
from argus.core.dyad import DyadExtractor
from argus.core.heuristic import score_dyad
from argus.core.normalize import TrackStore
from argus.core.params import Provenance, audit, unfitted
from argus.core.scene import SceneAggregator


class TestProvenance:
    def test_every_asserted_param_explains_itself(self):
        from argus.core import params

        for name in unfitted():
            p = getattr(params, name)
            assert len(p.why) > 40, f"{name} is a guess with no rationale recorded"

    def test_audit_covers_all_params(self):
        buckets = audit()
        total = sum(len(v) for v in buckets.values())
        assert total >= 12, "params moved out of the audited module"
        assert buckets[Provenance.ASSERTED.value], (
            "no ASSERTED params left -- if genuinely all fitted, record the "
            "experiments in docs/DECISIONS.md and delete this assertion"
        )

    def test_unfitted_params_are_documented_as_a_shipping_blocker(self):
        """A reminder with teeth: these numbers gate any performance claim."""
        blockers = unfitted()
        assert "MOB_IN_DEGREE" in blockers
        assert "ENGAGEMENT_HALF_LIFE_S" in blockers
        assert "AGGRESSION_HALF_LIFE_S" in blockers


def _run(name: str):
    store, ex, agg = TrackStore(), DyadExtractor(), SceneAggregator()
    out = []
    for t, people in SCENARIOS[name](960, 620):
        states = store.update(people, t)
        dyads = ex.extract(states, t)
        ev = {k: score_dyad(d) for k, d in dyads.items()}
        v = agg.aggregate(dyads, {k: e.score for k, e in ev.items()}, states, t)
        out.append((states, dyads, ev, v))
    return out


class TestScenarioSmoke:
    """Plumbing only. Deliberately asserts nothing about tiers or patterns.

    Tier and pattern outcomes depend entirely on ASSERTED thresholds, so pinning
    them here would freeze today's guesses into the test suite and make the real
    fit look like a regression.
    """

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_runs_without_error_and_stays_finite(self, name):
        frames = _run(name)
        assert frames, f"{name} produced no frames"
        for states, dyads, ev, v in frames:
            for d in dyads.values():
                assert np.isfinite(d.features).all(), f"{name}: non-finite features"
            for e in ev.values():
                assert 0.0 <= e.score <= 1.0
            assert v.max_in_degree >= 0
            assert set(v.victims) <= set(v.involved)
            assert set(v.aggressors) <= set(v.involved)

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_tracking_identities_are_stable(self, name):
        """A plumbing property, independent of any threshold."""
        frames = _run(name)
        ids = [frozenset(s) for s, _, _, _ in frames[5:]]
        assert len(set(ids)) == 1, f"{name}: track ids churned mid-scenario"


class TestPhysicsInvariants:
    """Sign and ordering properties that hold regardless of parameter values."""

    def test_hug_scores_below_one_on_one(self):
        """A relative ordering, not a threshold.

        This is safe to assert because it compares two scenarios under the same
        parameters: whatever the constants are, an embrace must not out-score an
        exchange of blows. It would still hold if every threshold changed.
        """
        peak = lambda n: max(  # noqa: E731
            (e.score for _, _, ev, _ in _run(n) for e in ev.values()), default=0.0
        )
        assert peak("hug") < peak("one_on_one"), "an embrace out-scored a fight"

    def test_onlookers_do_not_raise_the_dyad_score(self):
        """Bystanders must change scene context, never the pair's own score."""
        p_alone = max(e.score for _, _, ev, _ in _run("one_on_one") for e in ev.values())
        crowd = [max(ev.values(), key=lambda e: e.score).score
                 for _, _, ev, _ in _run("crowd") if ev]
        assert max(crowd) <= p_alone + 1e-6, "crowd context leaked into dyad scoring"
