"""Correctness tests for the normalization and dyad geometry.

The scale-invariance test is the load-bearing one. The entire premise -- that a
model trained on one camera transfers to cameras it has never seen -- reduces to
the claim that identical behaviour yields identical features at any apparent
size. If that regresses, nothing downstream can be trusted.
"""

from __future__ import annotations

import numpy as np
import pytest

from argus.core.dyad import DyadExtractor, predict_strike
from argus.core.normalize import TrackStore
from argus.core.schema import KP
from tests.synthetic import local_pose, make_person, punch_sequence

FPS = 15.0
DT = 1.0 / FPS


def run_scene(frames: list[list], fps: float = FPS):
    """Feed frames of `Person` lists through the real pipeline."""
    store, extractor = TrackStore(), DyadExtractor()
    history = []
    for i, people in enumerate(frames):
        t = i / fps
        states = store.update(people, t)
        history.append((states, extractor.extract(states, t)))
    return history


class TestScaleInvariance:
    def test_identical_motion_at_different_scales_gives_identical_features(self):
        """Same behaviour, two apparent sizes -> the same feature vector.

        This is the property that makes one model work on many cameras.
        """
        poses = punch_sequence(n=12)
        scenes = {}
        for tag, (torso, sep, origin) in {
            "near": (120.0, 1.8, (400.0, 500.0)),
            "far": (38.0, 1.8, (90.0, 120.0)),
        }.items():
            frames = []
            for pose in poses:
                a = make_person(1, origin, torso, pose)
                b = make_person(2, (origin[0] + sep * torso, origin[1]), torso)
                frames.append([a, b])
            scenes[tag] = run_scene(frames)

        near = scenes["near"][-1][1][(1, 2)].features
        far = scenes["far"][-1][1][(1, 2)].features

        assert np.allclose(near, far, atol=2e-2), (
            "features drifted with apparent size; "
            f"max delta {np.abs(near - far).max():.4f}"
        )

    def test_translation_invariance(self):
        """Moving the whole scene across the frame must not change features."""
        poses = punch_sequence(n=10)
        out = []
        for origin in [(200.0, 200.0), (1300.0, 780.0)]:
            frames = [
                [make_person(1, origin, 80.0, p),
                 make_person(2, (origin[0] + 150.0, origin[1]), 80.0)]
                for p in poses
            ]
            out.append(run_scene(frames)[-1][1][(1, 2)].features)
        assert np.allclose(out[0], out[1], atol=1e-3)


class TestStrikePrediction:
    def _approach(self, speed_tl: float, n: int = 8, receding: bool = False, sep: float = 3.0):
        """B stands still; A's right wrist travels toward B's head.

        `sep` is chosen so a punch-speed limb has several frames of flight
        before contact -- at 15 fps a 9 TL/s strike crosses one torso-length in
        under two frames, so a tight gap leaves nothing to detect.
        """
        torso = 100.0
        frames = []
        for i in range(n):
            travel = speed_tl * (i * DT) * (-1.0 if receding else 1.0)
            pose = local_pose()
            # Wrist at head height, closing the horizontal gap to B.
            pose[KP.R_WRIST] = (0.40 + travel, -1.10)
            a = make_person(1, (300.0, 400.0), torso, pose)
            b = make_person(2, (300.0 + sep * torso, 400.0), torso)
            frames.append([a, b])
        return run_scene(frames)

    def test_fires_on_fast_approaching_limb(self):
        hist = self._approach(speed_tl=9.0)
        strikes = [d[(1, 2)].strike for _, d in hist]
        assert any(s is not None for s in strikes), "no strike predicted for a 9 TL/s punch"
        hit = next(s for s in strikes if s is not None)
        assert hit.attacker == 1 and hit.target == 2
        assert 0.0 <= hit.time_to_contact <= 0.30
        assert hit.limb in (int(KP.L_WRIST), int(KP.R_WRIST))
        assert hit.speed >= 4.0

    def test_fires_before_contact(self):
        """The alert must lead the impact -- that is the entire point."""
        hist = self._approach(speed_tl=9.0)
        gap_tl, first_hit = [], None
        for i, (states, dyads) in enumerate(hist):
            a, b = states[1], states[2]
            scale = 0.5 * (a.torso_len + b.torso_len)
            gap_tl.append(float(np.linalg.norm(b.head_px - a.xy_px[KP.R_WRIST])) / scale)
            if first_hit is None and dyads[(1, 2)].strike is not None:
                first_hit = i
        assert first_hit is not None
        assert gap_tl[first_hit] > 0.55, (
            f"fired at {gap_tl[first_hit]:.2f} TL from the head -- that is contact, not prediction"
        )

    def test_silent_on_slow_reach(self):
        """A handshake-speed reach must not read as a strike."""
        hist = self._approach(speed_tl=1.2)
        assert all(d[(1, 2)].strike is None for _, d in hist)

    def test_silent_on_receding_limb(self):
        hist = self._approach(speed_tl=9.0, receding=True)
        assert all(d[(1, 2)].strike is None for _, d in hist)

    def test_silent_when_aimed_away(self):
        """Fast limb, but the trajectory misses -- e.g. a celebratory fist pump."""
        torso = 100.0
        frames = []
        for i in range(8):
            pose = local_pose()
            pose[KP.R_WRIST] = (0.40, -1.00 - 9.0 * (i * DT))  # straight up
            frames.append([
                make_person(1, (300.0, 400.0), torso, pose),
                make_person(2, (300.0 + 1.6 * torso, 400.0), torso),
            ])
        hist = run_scene(frames)
        assert all(d[(1, 2)].strike is None for _, d in hist)


class TestDyadConstruction:
    def test_pairs_are_canonically_ordered(self):
        frames = [[make_person(7, (100.0, 100.0), 60.0),
                   make_person(3, (220.0, 100.0), 60.0)] for _ in range(3)]
        _, dyads = run_scene(frames)[-1]
        assert list(dyads) == [(3, 7)], "dyad key must be sorted by track id"

    def test_distant_pairs_are_pruned(self):
        frames = [[make_person(1, (100.0, 400.0), 60.0),
                   make_person(2, (2000.0, 400.0), 60.0)] for _ in range(3)]
        _, dyads = run_scene(frames)[-1]
        assert dyads == {}

    def test_closing_velocity_sign(self):
        """Approaching must be negative distance-rate, separating positive."""
        def rate(step: float) -> float:
            frames = [[make_person(1, (300.0, 400.0), 80.0),
                       make_person(2, (300.0 + 240.0 + step * i, 400.0), 80.0)]
                      for i in range(6)]
            return float(run_scene(frames)[-1][1][(1, 2)].features[1])

        assert rate(-12.0) < -0.1, "approach should give negative dist_rate"
        assert rate(+12.0) > 0.1, "separation should give positive dist_rate"

    def test_features_are_finite(self):
        """Degenerate geometry must never emit NaN/Inf into the model."""
        pose = local_pose()
        pose[KP.NOSE] = (np.nan, np.nan)
        pose[KP.L_WRIST] = (np.nan, np.nan)
        frames = [[make_person(1, (300.0, 400.0), 70.0, pose),
                   make_person(2, (420.0, 400.0), 70.0)] for _ in range(4)]
        for _, dyads in run_scene(frames):
            for d in dyads.values():
                assert np.isfinite(d.features).all()


class TestTrackStore:
    def test_recycled_track_id_gets_fresh_state(self):
        """A reused id must not inherit the previous person's velocity history."""
        store = TrackStore(max_age_s=0.5)
        store.update([make_person(1, (100.0, 100.0), 60.0)], t=0.0)
        # Same id reappears far away after a long gap: a different human.
        states = store.update([make_person(1, (900.0, 700.0), 60.0)], t=5.0)
        speed = np.linalg.norm(states[1].vel_tl, axis=1).max()
        assert speed == pytest.approx(0.0), "stale history leaked into a new track"
