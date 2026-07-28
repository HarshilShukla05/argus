"""Synthetic scenarios for exercising the pipeline without a camera or actors.

Some behaviour cannot be staged conveniently -- a five-on-one assault needs six
people -- and some needs to be exactly repeatable to be worth watching. These
generate skeleton sequences directly, so the whole stack above pose estimation
runs on them unchanged.

They are a *demonstration and debugging* aid, never training or eval data: the
motion is scripted, so a model that scored well here would only have learned our
own assumptions back.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from argus.core.schema import KP, NUM_KP, Person

TORSO = 78.0
FPS = 15.0

_CANON = {
    KP.NOSE: (0.00, -1.40),
    KP.L_SHOULDER: (-0.25, -1.00), KP.R_SHOULDER: (0.25, -1.00),
    KP.L_ELBOW: (-0.35, -0.55), KP.R_ELBOW: (0.35, -0.55),
    KP.L_WRIST: (-0.40, -0.10), KP.R_WRIST: (0.40, -0.10),
    KP.L_HIP: (-0.18, 0.00), KP.R_HIP: (0.18, 0.00),
    KP.L_KNEE: (-0.20, 0.85), KP.R_KNEE: (0.20, 0.85),
    KP.L_ANKLE: (-0.20, 1.70), KP.R_ANKLE: (0.20, 1.70),
}


def _pose() -> np.ndarray:
    xy = np.zeros((NUM_KP, 2), np.float32)
    for kp, v in _CANON.items():
        xy[kp] = v
    return xy


def _person(tid: int, centre, pose=None, torso: float = TORSO) -> Person:
    local = _pose() if pose is None else pose
    xy = local * torso + np.asarray(centre, np.float32)
    return Person(
        track_id=tid,
        xy=xy.astype(np.float32),
        conf=np.full(NUM_KP, 0.9, np.float32),
        bbox=(float(xy[:, 0].min()), float(xy[:, 1].min()),
              float(xy[:, 0].max()), float(xy[:, 1].max())),
    )


def _strike_pose(origin, target, travel: float) -> np.ndarray:
    """Right wrist driven from its rest position toward a world point."""
    pose = _pose()
    start = np.asarray(origin, np.float64) + np.array(_CANON[KP.R_WRIST]) * TORSO
    d = np.asarray(target, np.float64) - start
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return pose
    pose[KP.R_WRIST] = np.array(_CANON[KP.R_WRIST]) + (d / n) * max(travel, 0.0)
    return pose


def one_on_one(w: int, h: int, n: int = 90) -> Iterator[tuple[float, list[Person]]]:
    """Two people approach, square up, then exchange blows."""
    cx, cy = w * 0.5, h * 0.60
    for i in range(n):
        t = i / FPS
        # Approach for the first third, then trade punches.
        gap = max(1.5, 4.0 - 0.06 * i) * TORSO
        a, b = (cx - gap / 2, cy), (cx + gap / 2, cy)
        if i < n // 3:
            pa, pb = _pose(), _pose()
        else:
            k = (i - n // 3) % 12
            travel = 9.0 * (k if k < 5 else 9 - k) / FPS
            if ((i - n // 3) // 12) % 2 == 0:
                pa = _strike_pose(a, (b[0], b[1] - 1.4 * TORSO), travel)
                pb = _pose()
            else:
                pa = _pose()
                pb = _strike_pose(b, (a[0], a[1] - 1.4 * TORSO), travel)
        yield t, [_person(1, a, pa), _person(2, b, pb)]


def mob_assault(w: int, h: int, n: int = 90) -> Iterator[tuple[float, list[Person]]]:
    """Five aggressors converging on one victim -- the in-degree case."""
    vx, vy = w * 0.5, h * 0.60
    ring = [(-2.3, 0.0), (2.3, 0.0), (0.0, -2.1), (-1.7, -1.5), (1.7, -1.5)]
    for i in range(n):
        t = i / FPS
        people = [_person(0, (vx, vy))]
        for j, (dx, dy) in enumerate(ring, start=1):
            pos = (vx + dx * TORSO, vy + dy * TORSO)
            k = (i + j * 3) % 14
            travel = 9.0 * (k if k < 5 else 9 - k) / FPS if i > 12 else 0.0
            pose = _strike_pose(pos, (vx, vy - 1.4 * TORSO), travel)
            people.append(_person(j, pos, pose))
        yield t, people


def hug(w: int, h: int, n: int = 90) -> Iterator[tuple[float, list[Person]]]:
    """Approach, embrace, hold, separate. Must never leave NORMAL."""
    cx, cy = w * 0.5, h * 0.60
    for i in range(n):
        t = i / FPS
        u = min(i / 30.0, 1.0) if i < 60 else max(1.0 - (i - 60) / 30.0, 0.0)
        gap = (3.4 - 2.2 * u) * TORSO
        a, b = (cx - gap / 2, cy), (cx + gap / 2, cy)
        pa, pb = _pose(), _pose()
        # Arms come up and around, slowly -- the kinematic opposite of a strike.
        pa[KP.R_WRIST] = (0.40 + 1.0 * u, -0.90 - 0.25 * u)
        pb[KP.L_WRIST] = (-0.40 - 1.0 * u, -0.90 - 0.25 * u)
        yield t, [_person(1, a, pa), _person(2, b, pb)]


def crowd_ring(w: int, h: int, n: int = 90) -> Iterator[tuple[float, list[Person]]]:
    """A one-on-one fight watched by a ring of stationary onlookers."""
    cx, cy = w * 0.5, h * 0.58
    for t, pair in one_on_one(w, h, n):
        people = list(pair)
        for j, ang in enumerate(np.linspace(0, 2 * np.pi, 7, endpoint=False), start=10):
            r = 4.3 * TORSO
            people.append(_person(j, (cx + r * np.cos(ang), cy + r * np.sin(ang) * 0.55)))
        yield t, people


SCENARIOS = {
    "one_on_one": one_on_one,
    "mob": mob_assault,
    "hug": hug,
    "crowd": crowd_ring,
}
