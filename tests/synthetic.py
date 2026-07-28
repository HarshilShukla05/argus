"""Synthetic skeletons for testing core geometry.

Poses are authored in torso-length units and then projected to pixels at an
arbitrary scale and position. That makes it trivial to assert the property the
whole design rests on: identical behaviour must produce identical features
regardless of how large or where in the frame it appears.
"""

from __future__ import annotations

import numpy as np

from argus.core.schema import KP, NUM_KP, Person

#: Neutral standing pose, mid-hip at origin, one torso-length to the shoulders.
#: Image convention: +y is down, so the head has negative y.
CANONICAL = {
    KP.NOSE: (0.00, -1.40),
    KP.L_SHOULDER: (-0.25, -1.00), KP.R_SHOULDER: (0.25, -1.00),
    KP.L_ELBOW: (-0.35, -0.55), KP.R_ELBOW: (0.35, -0.55),
    KP.L_WRIST: (-0.40, -0.10), KP.R_WRIST: (0.40, -0.10),
    KP.L_HIP: (-0.18, 0.00), KP.R_HIP: (0.18, 0.00),
    KP.L_KNEE: (-0.20, 0.85), KP.R_KNEE: (0.20, 0.85),
    KP.L_ANKLE: (-0.20, 1.70), KP.R_ANKLE: (0.20, 1.70),
}


def local_pose(**overrides: tuple[float, float]) -> np.ndarray:
    """Canonical pose in torso-length units, with named joints replaced."""
    xy = np.zeros((NUM_KP, 2), np.float32)
    for kp, (x, y) in CANONICAL.items():
        xy[kp] = (x, y)
    for name, val in overrides.items():
        xy[KP[name.upper()]] = val
    return xy


def make_person(
    track_id: int,
    center: tuple[float, float],
    torso_px: float,
    pose: np.ndarray | None = None,
    conf: float = 0.9,
) -> Person:
    """Project a torso-length pose to pixels at a given size and location."""
    local = local_pose() if pose is None else pose.astype(np.float32)
    xy = local * torso_px + np.asarray(center, np.float32)
    box = (
        float(xy[:, 0].min()), float(xy[:, 1].min()),
        float(xy[:, 0].max()), float(xy[:, 1].max()),
    )
    return Person(
        track_id=track_id,
        xy=xy.astype(np.float32),
        conf=np.full(NUM_KP, conf, np.float32),
        bbox=box,
    )


def punch_sequence(
    n: int = 16,
    fps: float = 15.0,
    reach_tl: float = 1.2,
) -> list[np.ndarray]:
    """A right arm extending horizontally toward a target, in local units.

    The wrist travels `reach_tl` torso-lengths over the sequence, which at 15 fps
    over ~1 s is a deliberately *slow* strike -- tests that need punch-speed
    kinematics should compress the timestamps rather than lengthen the reach.
    """
    poses = []
    for i in range(n):
        u = i / max(n - 1, 1)
        pose = local_pose()
        pose[KP.R_WRIST] = (0.40 + reach_tl * u, -1.00)
        pose[KP.R_ELBOW] = (0.35 + reach_tl * u * 0.45, -0.80)
        poses.append(pose)
    return poses
