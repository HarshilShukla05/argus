"""Scene-level aggregation over dyad verdicts.

Why this layer exists
---------------------
The dyad remains the unit of inference (D1), and it handles group violence
better than it first appears: five people beating one person decomposes into
five dyads, each independently showing a limb accelerating toward the victim.
Group violence produces *more* evidence, not less.

What a per-dyad view cannot express is everything that is a property of the
*configuration* rather than of any pair:

* **Mob assault.** Five attackers converging on one victim is not five
  independent fights. It is a categorically more severe event, and the thing
  that identifies it -- many aggressors sharing one target -- is only visible
  once dyads are assembled into a directed graph.
* **Onlooker ring.** A real fight grows a ring of stationary people oriented
  inward. Celebration and sport do not. This is one of the most reliable
  discriminators available in CCTV and it is invisible to any single pair.
* **Dispersal.** People fleeing radially from a point is strong corroboration
  that something happened at that point, and is sometimes detectable when the
  violence itself is occluded by the crowd around it.

So: dyads decide *whether*, the scene graph decides *how bad* and *who*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from argus.core.dyad import DyadState
from argus.core.normalize import PersonState
from argus.core.schema import Tier


class Pattern(IntEnum):
    """Configuration of an incident. Ordered by severity."""

    NONE = 0
    ONE_ON_ONE = 1
    BRAWL = 2          # several mutually-engaged pairs
    MOB_ASSAULT = 3    # many aggressors, one victim


@dataclass(slots=True)
class SceneVerdict:
    tier: Tier
    pattern: Pattern
    score: float                      # strongest dyad score
    involved: list[int] = field(default_factory=list)
    victims: list[int] = field(default_factory=list)
    aggressors: list[int] = field(default_factory=list)
    max_in_degree: int = 0            # most aggressors on any one person
    n_active_dyads: int = 0
    onlookers: int = 0
    dispersal: float = 0.0            # mean radial speed away from the hotspot
    features: dict[str, float] = field(default_factory=dict)


def _instant_aggression(d: DyadState) -> float:
    """Signed evidence of who is acting on whom, this frame only.

    Positive means `key[0]` is acting on `key[1]`. A confirmed ballistic strike
    dominates, since it is direct evidence of a limb on a collision course;
    otherwise fall back on which wrist is closing faster on the other's head.

    Simultaneous strikes in both directions cancel to zero. That is the correct
    reading of a mutual exchange: there is no aggressor to name, and picking one
    anyway would inflate someone's in-degree and misclassify a two-way scuffle
    as an assault.

    Only *closing* motion counts. A wrist travelling away from someone's head is
    retraction, and retraction is not evidence that the other person is the
    aggressor -- it is the second half of the aggressor's own punch. Treating
    the receding phase as reverse evidence made it cancel, and often outweigh,
    the strike that caused it, because the strike term is capped while a raw
    rate is not. Each direction is therefore rectified independently and only
    then differenced.
    """
    if d.mutual_strike:
        return 0.0
    if d.strike_ab is not None:
        return 4.0
    if d.strike_ba is not None:
        return -4.0

    # Negative rate = closing. Rectify, then scale so a fast approach is
    # comparable in weight to a confirmed strike without ever exceeding it.
    closing_a = min(max(0.0, -float(d.features[9])), 8.0) * 0.4
    closing_b = min(max(0.0, -float(d.features[11])), 8.0) * 0.4
    return closing_a - closing_b


class AggressionTracker:
    """Accumulates directional evidence per dyad over time.

    Instantaneous direction is not usable. A punch retracts as fast as it
    extends, so the frame after impact the wrist-closing rate inverts and a
    naive reading concludes the victim is the aggressor. Across a real exchange
    of blows the assignment would oscillate every few frames, and `in_degree` --
    the whole basis of mob detection -- would be noise.

    Evidence is therefore integrated with an exponential decay, so a burst of
    strikes in one direction outweighs the retraction that necessarily follows
    each one. The half-life is set longer than a strike-and-recover cycle
    (~0.5 s) but short enough that roles can still genuinely reverse when a
    victim fights back.
    """

    def __init__(self, half_life_s: float = 1.5, deadband: float = 0.8) -> None:
        self.half_life_s = half_life_s
        self.deadband = deadband
        self._acc: dict[tuple[int, int], float] = {}
        self._w: dict[tuple[int, int], float] = {}
        self._t: dict[tuple[int, int], float] = {}

    def update(self, dyads: dict[tuple[int, int], DyadState], t: float) -> None:
        for key, d in dyads.items():
            prev_t = self._t.get(key)
            dt = max(t - prev_t, 1e-3) if prev_t is not None else 1.0 / 15.0
            decay = 0.5 ** (dt / self.half_life_s)
            self._acc[key] = self._acc.get(key, 0.0) * decay + _instant_aggression(d) * (1 - decay)
            self._w[key] = self._w.get(key, 0.0) * decay + (1 - decay)
            self._t[key] = t
        for key in [k for k in self._acc if k not in dyads]:
            del self._acc[key], self._w[key], self._t[key]

    def direction(self, key: tuple[int, int]) -> tuple[int, int] | None:
        """Accumulated aggressor -> target, or None if the exchange is mutual.

        None is the honest answer for a symmetric scuffle; inventing an
        aggressor there would corrupt the in-degree count mob detection reads.
        """
        w = self._w.get(key, 0.0)
        if w < 1e-6:
            return None
        # Bias-corrected: a zero-initialized EMA needs many samples to reach the
        # true mean, and at 15 fps a whole punch would land before the raw
        # accumulator cleared the deadband. Dividing by the accumulated weight
        # makes the estimate unbiased from the very first frame while still
        # decaying old evidence at the intended half-life.
        acc = self._acc.get(key, 0.0) / w
        if abs(acc) < self.deadband:
            return None
        a, b = key
        return (a, b) if acc > 0 else (b, a)

    def reset(self) -> None:
        self._acc.clear()
        self._w.clear()
        self._t.clear()


class EngagementTracker:
    """Decaying peak score per dyad -- how recently a pair was violent.

    Aggressors in a group assault take turns. At any single frame only one or
    two are actually mid-strike, so a scene layer that counts instantaneously
    active dyads sees a rotation of separate one-on-one fights and never reaches
    the in-degree that identifies a mob. Measured on the `mob` scenario: five
    attackers, but never more than one concurrent active dyad.

    Holding a decaying maximum means a pair that struck half a second ago still
    counts as engaged, so concurrent aggressors accumulate even though their
    blows are staggered. Decay rather than a fixed window so engagement fades
    smoothly instead of dropping off a cliff.
    """

    def __init__(self, half_life_s: float = 1.2) -> None:
        self.half_life_s = half_life_s
        self._peak: dict[tuple[int, int], float] = {}
        self._t: dict[tuple[int, int], float] = {}

    def update(self, scores: dict[tuple[int, int], float], t: float) -> dict[tuple[int, int], float]:
        for key, s in scores.items():
            prev_t = self._t.get(key)
            decay = 0.5 ** (max(t - prev_t, 0.0) / self.half_life_s) if prev_t is not None else 0.0
            self._peak[key] = max(s, self._peak.get(key, 0.0) * decay)
            self._t[key] = t
        for key in [k for k in self._peak if k not in scores]:
            del self._peak[key], self._t[key]
        return dict(self._peak)

    def reset(self) -> None:
        self._peak.clear()
        self._t.clear()


def _onlooker_ring(
    states: dict[int, PersonState],
    involved: set[int],
    centroid: np.ndarray,
    scale: float,
    radius_tl: float = 6.0,
    max_speed_tl: float = 1.0,
) -> int:
    """Count near-stationary bystanders oriented toward the hotspot.

    Deliberately requires *low* motion: people walking past a scene happen to
    point at it constantly, and counting them would turn any busy corridor into
    a permanent fight.
    """
    n = 0
    for tid, s in states.items():
        if tid in involved:
            continue
        d = s.mid_hip - centroid
        dist = float(np.linalg.norm(d)) / scale
        if dist > radius_tl or dist < 1e-3:
            continue
        if float(np.linalg.norm(s.vel_tl[[7, 8]].mean(axis=0))) > max_speed_tl:
            continue
        # Facing test: the shoulder line should be roughly perpendicular to the
        # direction of the hotspot, i.e. the body is turned to look at it.
        axis = s.shoulder_axis()
        na = float(np.linalg.norm(axis))
        if na < 1e-6:
            continue
        cross = abs(float(axis[0] * d[1] - axis[1] * d[0])) / (na * float(np.linalg.norm(d)))
        if cross > 0.6:
            n += 1
    return n


def _dispersal(
    states: dict[int, PersonState],
    involved: set[int],
    centroid: np.ndarray,
    scale: float,
    radius_tl: float = 10.0,
) -> float:
    """Mean outward radial speed of uninvolved people near the hotspot."""
    speeds = []
    for tid, s in states.items():
        if tid in involved:
            continue
        d = s.mid_hip - centroid
        dist = float(np.linalg.norm(d))
        if dist / scale > radius_tl or dist < 1e-3:
            continue
        v = s.vel_tl[[7, 8]].mean(axis=0)
        speeds.append(float(v @ (d / dist)))  # positive = moving away
    return float(np.mean(speeds)) if speeds else 0.0


class SceneAggregator:
    """Assembles dyad verdicts into one scene-level decision.

    Args:
        active_threshold: Dyad score above which a pair counts as engaged.
        mob_in_degree: Aggressors on a single victim at or above which the
            incident is classified `MOB_ASSAULT`.
    """

    def __init__(
        self,
        active_threshold: float = 0.60,
        confirm_threshold: float = 0.85,
        mob_in_degree: int = 3,
    ) -> None:
        self.active_threshold = active_threshold
        self.confirm_threshold = confirm_threshold
        self.mob_in_degree = mob_in_degree
        self.aggression = AggressionTracker()
        self.engagement = EngagementTracker()

    def reset(self) -> None:
        self.aggression.reset()
        self.engagement.reset()

    def aggregate(
        self,
        dyads: dict[tuple[int, int], DyadState],
        scores: dict[tuple[int, int], float],
        states: dict[int, PersonState],
        t: float | None = None,
    ) -> SceneVerdict:
        now = t if t is not None else max((d.t for d in dyads.values()), default=0.0)
        self.aggression.update(dyads, now)
        engaged = self.engagement.update(scores, now)
        active = {k: engaged[k] for k in scores if engaged.get(k, 0.0) >= self.active_threshold}
        if not active:
            fast = [k for k, d in dyads.items() if d.strike is not None]
            top = max(scores.values()) if scores else 0.0
            return SceneVerdict(
                tier=Tier.WATCH if fast else Tier.NORMAL,
                pattern=Pattern.NONE,
                score=top,
                involved=sorted({t for k in fast for t in k}),
                n_active_dyads=0,
            )

        involved: set[int] = {t for k in active for t in k}
        in_degree: dict[int, set[int]] = {}
        mutual = 0
        for key in active:
            direction = self.aggression.direction(key)
            if direction is None:
                mutual += 1
                continue
            att, tgt = direction
            in_degree.setdefault(tgt, set()).add(att)

        max_in = max((len(v) for v in in_degree.values()), default=0)
        victims = sorted(t for t, v in in_degree.items() if len(v) >= self.mob_in_degree)
        aggressors = sorted({a for t in victims for a in in_degree[t]})

        if max_in >= self.mob_in_degree:
            pattern = Pattern.MOB_ASSAULT
        elif len(active) >= 2 or mutual >= 2:
            pattern = Pattern.BRAWL
        else:
            pattern = Pattern.ONE_ON_ONE

        pts = np.array([states[t].mid_hip for t in involved if t in states])
        centroid = pts.mean(axis=0) if len(pts) else np.zeros(2, np.float32)
        scale = float(np.mean([states[t].torso_len for t in involved if t in states]) or 1.0)

        onlookers = _onlooker_ring(states, involved, centroid, scale)
        dispersal = _dispersal(states, involved, centroid, scale)
        top = max(active.values())

        # A mob assault is confirmed on configuration as well as on score: many
        # aggressors on one victim is not a marginal call, and waiting for a
        # single dyad to clear a high bar wastes the corroboration the extra
        # attackers already provide.
        if pattern is Pattern.MOB_ASSAULT or top >= self.confirm_threshold:
            tier = Tier.CONFIRMED
        else:
            tier = Tier.IMMINENT

        return SceneVerdict(
            tier=tier,
            pattern=pattern,
            score=top,
            involved=sorted(involved),
            victims=victims,
            aggressors=aggressors,
            max_in_degree=max_in,
            n_active_dyads=len(active),
            onlookers=onlookers,
            dispersal=dispersal,
            features={
                "mutual_dyads": float(mutual),
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
            },
        )
