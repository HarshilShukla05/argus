"""Scene-level aggregation: group violence, mob detection, crowd context."""

from __future__ import annotations

import numpy as np
import pytest

from argus.core.dyad import DyadExtractor
from argus.core.normalize import TrackStore
from argus.core.scene import Pattern, SceneAggregator
from argus.core.schema import KP, Tier
from tests.synthetic import local_pose, make_person

FPS = 15.0
DT = 1.0 / FPS
TORSO = 90.0


def build(layout, n_frames: int = 6, attack: dict[int, tuple[float, float]] | None = None):
    """Run a scene through the real pipeline.

    Args:
        layout: {track_id: (x, y)} pixel positions.
        attack: {attacker_id: (target_x, target_y)} -- that person's right wrist
            drives toward the given point at punch speed.

    The trajectory is aimed from the wrist's own starting position, not from the
    body origin. Aiming from the hip leaves the wrist travelling on a parallel
    line that never converges, and the ballistic predictor -- correctly --
    refuses to call that a strike.
    """
    store, ex = TrackStore(), DyadExtractor()
    attack = attack or {}
    wrist0 = np.array(local_pose()[KP.R_WRIST], dtype=np.float64)
    frames = []
    for i in range(n_frames):
        t = i * DT
        people = []
        for tid, (x, y) in layout.items():
            pose = local_pose()
            if tid in attack:
                start = np.array([x, y]) + wrist0 * TORSO
                d = np.array(attack[tid], dtype=np.float64) - start
                d /= max(float(np.linalg.norm(d)), 1e-6)
                pose[KP.R_WRIST] = wrist0 + d * 9.0 * t
            people.append(make_person(tid, (x, y), TORSO, pose))
        states = store.update(people, t)
        frames.append((states, ex.extract(states, t), t))
    return frames


def verdict(frames, score_fn, agg: SceneAggregator | None = None):
    """Replay a scene through one aggregator and return the final verdict.

    Replaying matters: aggressor direction is accumulated over time, so an
    aggregator shown only the last frame sees a punch mid-retraction and has no
    memory of the approach that preceded it.
    """
    agg = agg or SceneAggregator()
    out = None
    for states, dyads, t in frames:
        out = agg.aggregate(dyads, {k: score_fn(k) for k in dyads}, states, t)
    return out


class TestMobAssault:
    def test_five_on_one_is_a_mob_not_five_fights(self):
        """The configuration, not just the scores, must drive the verdict."""
        vx, vy = 500.0, 400.0
        layout = {0: (vx, vy)}  # victim
        ring = [(-2.2, 0), (2.2, 0), (0, -2.2), (0, 2.2), (-1.6, -1.6)]
        for i, (dx, dy) in enumerate(ring, start=1):
            layout[i] = (vx + dx * TORSO, vy + dy * TORSO)
        attack = {i: (vx, vy - 1.2 * TORSO) for i in range(1, 6)}

        frames = build(layout, attack=attack)
        # Every attacker->victim dyad reads as violent; attacker-attacker pairs do not.
        v = verdict(frames, lambda k: 0.95 if 0 in k else 0.1)
        assert v.pattern is Pattern.MOB_ASSAULT, f"got {v.pattern!r}"
        assert v.tier is Tier.CONFIRMED
        assert v.max_in_degree >= 3, f"in-degree {v.max_in_degree}"
        assert v.victims == [0], f"victim should be track 0, got {v.victims}"
        assert len(v.aggressors) >= 3

    def test_one_on_one_is_not_a_mob(self):
        layout = {1: (400.0, 400.0), 2: (400.0 + 2.2 * TORSO, 400.0)}
        frames = build(layout, attack={1: (400.0 + 2.2 * TORSO, 400.0 - 1.4 * TORSO)})
        v = verdict(frames, lambda k: 0.95)
        assert v.pattern is Pattern.ONE_ON_ONE
        assert v.max_in_degree <= 1

    def test_two_separate_pairs_is_a_brawl_not_a_mob(self):
        """Concurrent fights must not be collapsed into a single victim."""
        layout = {
            1: (200.0, 400.0), 2: (200.0 + 2.2 * TORSO, 400.0),
            3: (900.0, 400.0), 4: (900.0 + 2.2 * TORSO, 400.0),
        }
        frames = build(layout, attack={
            1: (200.0 + 2.2 * TORSO, 400.0 - 1.4 * TORSO),
            3: (900.0 + 2.2 * TORSO, 400.0 - 1.4 * TORSO),
        })
        v = verdict(frames, lambda k: 0.95 if k in ((1, 2), (3, 4)) else 0.1)
        assert v.pattern is Pattern.BRAWL
        assert v.max_in_degree < 3


class TestAggressionDirection:
    """Regression cover for direction inversion on retraction.

    A punch retracts as fast as it extends. Read instantaneously, the frame
    after impact says the wrist is moving *away*, and the aggressor/victim
    assignment flips -- which across an exchange of blows would make in_degree,
    and therefore mob detection, pure noise.
    """

    def _punch_and_retract(self, n_out: int = 4, n_back: int = 5):
        store, ex = TrackStore(), DyadExtractor()
        wrist0 = np.array(local_pose()[KP.R_WRIST], dtype=np.float64)
        sep = 3.0 * TORSO
        ax, ay = 400.0, 400.0
        target = np.array([ax + sep, ay - 1.4 * TORSO])
        start = np.array([ax, ay]) + wrist0 * TORSO
        d = (target - start) / np.linalg.norm(target - start)

        frames = []
        for i in range(n_out + n_back):
            t = i * DT
            # Extend to full reach, then pull back along the same line.
            travel = 9.0 * (i * DT) if i < n_out else 9.0 * ((2 * n_out - i - 1) * DT)
            pose = local_pose()
            pose[KP.R_WRIST] = wrist0 + d * max(travel, 0.0)
            people = [
                make_person(1, (ax, ay), TORSO, pose),
                make_person(2, (ax + sep, ay), TORSO),
            ]
            states = store.update(people, t)
            frames.append((states, ex.extract(states, t), t))
        return frames

    def test_direction_survives_retraction(self):
        frames = self._punch_and_retract()
        agg = SceneAggregator()
        seen = []
        for states, dyads, t in frames:
            agg.aggregate(dyads, dict.fromkeys(dyads, 0.9), states, t)
            seen.append(agg.aggression.direction((1, 2)))

        settled = [d for d in seen[2:] if d is not None]
        assert settled, "no direction ever established"
        assert all(d == (1, 2) for d in settled), (
            f"aggressor flipped during retraction: {seen}"
        )

    def test_mutual_exchange_has_no_single_aggressor(self):
        """Both parties striking is a scuffle -- inventing an aggressor is wrong."""
        store, ex = TrackStore(), DyadExtractor()
        wrist0 = np.array(local_pose()[KP.R_WRIST], dtype=np.float64)
        sep = 3.0 * TORSO
        frames = []
        for i in range(6):
            t = i * DT
            travel = 9.0 * t
            pa, pb = local_pose(), local_pose()
            pa[KP.R_WRIST] = wrist0 + np.array([travel, 0.0])
            pb[KP.R_WRIST] = wrist0 + np.array([-travel, 0.0])
            states = store.update(
                [make_person(1, (400.0, 400.0), TORSO, pa),
                 make_person(2, (400.0 + sep, 400.0), TORSO, pb)], t
            )
            frames.append((states, ex.extract(states, t), t))
        agg = SceneAggregator()
        for states, dyads, t in frames:
            agg.aggregate(dyads, dict.fromkeys(dyads, 0.9), states, t)
        assert agg.aggression.direction((1, 2)) is None


class TestCrowdContext:
    def test_onlooker_ring_is_counted(self):
        """Stationary people facing the incident are the classic fight signature."""
        cx, cy = 500.0, 400.0
        layout = {1: (cx - 1.1 * TORSO, cy), 2: (cx + 1.1 * TORSO, cy)}
        for i, ang in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False), start=3):
            layout[i] = (cx + 4.0 * TORSO * np.cos(ang), cy + 4.0 * TORSO * np.sin(ang))

        frames = build(layout, attack={1: (cx + 1.1 * TORSO, cy - 1.4 * TORSO)})
        v = verdict(frames, lambda k: 0.95 if k == (1, 2) else 0.05)
        assert v.onlookers >= 2, f"expected a ring, counted {v.onlookers}"

    def test_moving_passersby_are_not_onlookers(self):
        """A busy corridor must not read as a permanent audience."""
        cx, cy = 500.0, 400.0
        store, ex = TrackStore(), DyadExtractor()
        for i in range(6):
            t = i * DT
            pose = local_pose()
            pose[KP.R_WRIST] = (0.4 + 9.0 * t, -1.10)
            people = [
                make_person(1, (cx - 1.1 * TORSO, cy), TORSO, pose),
                make_person(2, (cx + 1.1 * TORSO, cy), TORSO),
            ]
            # Bystanders walking briskly across the scene.
            for j, y0 in enumerate((cy - 3.5 * TORSO, cy + 3.5 * TORSO), start=3):
                people.append(make_person(j, (cx - 3 * TORSO + 40.0 * i, y0), TORSO))
            states = store.update(people, t)
            dyads = ex.extract(states, t)
        v = SceneAggregator().aggregate(dyads, {k: (0.95 if k == (1, 2) else 0.05) for k in dyads}, states, t)
        assert v.onlookers == 0, f"moving passers-by counted as onlookers: {v.onlookers}"


class TestQuietScenes:
    def test_no_active_dyads_is_normal(self):
        layout = {1: (200.0, 400.0), 2: (200.0 + 2.5 * TORSO, 400.0)}
        frames = build(layout)
        v = verdict(frames, lambda k: 0.05)
        assert v.tier is Tier.NORMAL
        assert v.pattern is Pattern.NONE

    def test_ballistic_strike_alone_raises_watch_not_alert(self):
        """The fast path corroborates; it must never alert by itself (D3).

        Sampled mid-flight: at 9 TL/s the wrist crosses a 3 TL gap in about
        4 frames at 15 fps, so a longer fixture would observe only the
        already-landed punch.
        """
        sep = 3.0 * TORSO
        layout = {1: (400.0, 400.0), 2: (400.0 + sep, 400.0)}
        frames = build(layout, n_frames=4, attack={1: (400.0 + sep, 400.0 - 1.4 * TORSO)})
        assert any(d.strike is not None for _, dy, _ in frames for d in dy.values()), \
            "fixture produced no strike"
        v = verdict(frames, lambda k: 0.05)
        assert v.tier is Tier.WATCH
        assert v.pattern is Pattern.NONE

    def test_empty_scene(self):
        v = SceneAggregator().aggregate({}, {}, {})
        assert v.tier is Tier.NORMAL and v.score == 0.0
