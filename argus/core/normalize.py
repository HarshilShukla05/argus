"""Per-person normalized kinematic state.

The single most important idea in this file: **nothing is measured in pixels.**

A pixel is not a unit of anything physical. The same punch produces a 200 px/s
wrist at 3 m from the camera and a 20 px/s wrist at 30 m; a model trained on
pixels learns the camera, not the behaviour, and collapses the moment it sees a
lens, mounting height or resolution it was not trained on.

Every quantity here is expressed in **torso-lengths** (and torso-lengths per
second). Torso length is a per-person, per-frame scale that tracks the subject's
apparent size, so dividing by it cancels depth and focal length to first order.
It is what lets one model generalize across cameras it has never seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from argus.core.filters import OneEuro
from argus.core.schema import HIPS, KP, NUM_KP, SHOULDERS, Person

#: Per-person feature block width. Must match `PERSON_FEATURE_NAMES`.
PERSON_FEATURE_NAMES: tuple[str, ...] = (
    "l_wrist_speed", "r_wrist_speed", "max_wrist_accel",
    "l_elbow_angle", "r_elbow_angle", "l_elbow_angvel", "r_elbow_angvel",
    "torso_twist", "torso_twist_rate",
    "com_speed", "com_vertical_vel", "com_jerk",
    "stance_width", "stance_width_rate",
    "l_ankle_speed", "r_ankle_speed",
    "body_height", "mean_conf",
)
N_PERSON_FEATURES = len(PERSON_FEATURE_NAMES)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros_like(v)


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle in radians between two 2-vectors; NaN-safe."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    ua, ub = _unit(a), _unit(b)
    return float(np.arccos(np.clip(float(ua @ ub), -1.0, 1.0)))


def _signed_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Signed angle from `a` to `b` in radians, in [-pi, pi]; NaN-safe."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


@dataclass(slots=True)
class PersonState:
    """Smoothed, scale-normalized state for one tracked person.

    `xy_px` is kept because dyad geometry needs a shared frame, but it is only
    ever consumed as a difference divided by a torso length.
    """

    track_id: int
    t: float
    xy_px: np.ndarray            # (13, 2) smoothed pixel coords
    torso_len: float             # px, smoothed
    vel_tl: np.ndarray           # (13, 2) torso-lengths / second
    acc_tl: np.ndarray           # (13, 2) torso-lengths / second^2
    bbox: tuple[float, float, float, float]
    conf: np.ndarray
    features: np.ndarray = field(default_factory=lambda: np.zeros(N_PERSON_FEATURES, np.float32))

    @property
    def mid_hip(self) -> np.ndarray:
        return (self.xy_px[KP.L_HIP] + self.xy_px[KP.R_HIP]) * 0.5

    @property
    def mid_shoulder(self) -> np.ndarray:
        return (self.xy_px[KP.L_SHOULDER] + self.xy_px[KP.R_SHOULDER]) * 0.5

    @property
    def head_px(self) -> np.ndarray:
        """Nose when visible, else mid-shoulder raised by a third of a torso.

        Head-strike distance is one of our strongest features, so it must
        degrade gracefully rather than vanish when the nose is occluded -- which
        in a real scuffle is most of the time.
        """
        nose = self.xy_px[KP.NOSE]
        if np.isfinite(nose).all():
            return nose
        ms = self.mid_shoulder
        return ms + (ms - self.mid_hip) * 0.33

    def shoulder_axis(self) -> np.ndarray:
        return self.xy_px[KP.R_SHOULDER] - self.xy_px[KP.L_SHOULDER]


class PersonTracker:
    """Maintains smoothed kinematic state for one track id across frames.

    Velocity is differentiated from *smoothed* positions using the real elapsed
    time, and only over finite samples. Both details matter: differentiating raw
    keypoints yields noise, and using frame index as the clock reports a punch
    as a slow reach whenever the stream drops a frame.
    """

    def __init__(self, track_id: int, min_cutoff: float = 1.0, beta: float = 0.30) -> None:
        self.track_id = track_id
        self._pos_filter = OneEuro((NUM_KP, 2), min_cutoff=min_cutoff, beta=beta)
        self._torso_filter = OneEuro((1,), min_cutoff=0.5, beta=0.05)
        self._prev: PersonState | None = None
        self._prev_vel: np.ndarray | None = None
        self._prev_acc: np.ndarray | None = None
        self.last_seen_t: float = -np.inf

    def update(self, person: Person, t: float) -> PersonState:
        dt = t - self._prev.t if self._prev is not None else 1.0 / 15.0
        dt = float(np.clip(dt, 1e-3, 1.0))

        # Torso length is smoothed first: it is the scale every other quantity,
        # including the position filter's own speed coupling, is measured in.
        raw_torso = np.array([person.torso_length], dtype=np.float32)
        torso = float(self._torso_filter(raw_torso, dt, scale=person.torso_length)[0])

        xy = self._pos_filter(person.xy.astype(np.float32), dt, scale=torso)

        vel = np.zeros((NUM_KP, 2), np.float32)
        acc = np.zeros((NUM_KP, 2), np.float32)
        if self._prev is not None:
            ok = np.isfinite(xy) & np.isfinite(self._prev.xy_px)
            vel[ok] = (xy[ok] - self._prev.xy_px[ok]) / dt / torso
            if self._prev_vel is not None:
                acc = (vel - self._prev_vel) / dt

        state = PersonState(
            track_id=self.track_id,
            t=t,
            xy_px=xy,
            torso_len=torso,
            vel_tl=vel,
            acc_tl=acc,
            bbox=person.bbox,
            conf=person.conf,
        )
        state.features = self._compute_features(state, dt)

        self._prev, self._prev_vel, self._prev_acc = state, vel, acc
        self.last_seen_t = t
        return state

    def _compute_features(self, s: PersonState, dt: float) -> np.ndarray:
        f = np.zeros(N_PERSON_FEATURES, np.float32)
        prev = self._prev
        speed = np.linalg.norm(s.vel_tl, axis=1)

        f[0] = speed[KP.L_WRIST]
        f[1] = speed[KP.R_WRIST]
        f[2] = max(
            float(np.linalg.norm(s.acc_tl[KP.L_WRIST])),
            float(np.linalg.norm(s.acc_tl[KP.R_WRIST])),
        )

        # Elbow flexion. A punch chambers (flexes) then extends explosively; the
        # extension *rate* leads the impact by roughly 100 ms.
        l_ang = _angle_between(
            s.xy_px[KP.L_SHOULDER] - s.xy_px[KP.L_ELBOW],
            s.xy_px[KP.L_WRIST] - s.xy_px[KP.L_ELBOW],
        )
        r_ang = _angle_between(
            s.xy_px[KP.R_SHOULDER] - s.xy_px[KP.R_ELBOW],
            s.xy_px[KP.R_WRIST] - s.xy_px[KP.R_ELBOW],
        )
        f[3], f[4] = np.nan_to_num(l_ang), np.nan_to_num(r_ang)
        if prev is not None:
            f[5] = (f[3] - prev.features[3]) / dt
            f[6] = (f[4] - prev.features[4]) / dt

        # Shoulder line rotated against hip line. Hip-driven torso rotation is
        # what powers a real strike, and it precedes the fist -- this is the
        # single most useful pre-flight signal we have.
        twist = _signed_angle(
            s.xy_px[KP.R_HIP] - s.xy_px[KP.L_HIP],
            s.shoulder_axis(),
        )
        f[7] = np.nan_to_num(twist)
        if prev is not None:
            # Unwrap so a wrap-around does not read as a violent snap.
            d = float(np.arctan2(np.sin(f[7] - prev.features[7]), np.cos(f[7] - prev.features[7])))
            f[8] = d / dt

        com_v = s.vel_tl[[KP.L_HIP, KP.R_HIP]].mean(axis=0)
        f[9] = float(np.linalg.norm(com_v))
        f[10] = float(com_v[1])  # +y is down in image space: a fall reads positive
        if prev is not None and self._prev_acc is not None:
            com_a = s.acc_tl[[KP.L_HIP, KP.R_HIP]].mean(axis=0)
            prev_a = self._prev_acc[[KP.L_HIP, KP.R_HIP]].mean(axis=0)
            f[11] = float(np.linalg.norm((com_a - prev_a) / dt))

        ankles = s.xy_px[[KP.L_ANKLE, KP.R_ANKLE]]
        if np.isfinite(ankles).all():
            f[12] = float(np.linalg.norm(ankles[0] - ankles[1])) / s.torso_len
        if prev is not None:
            f[13] = (f[12] - prev.features[12]) / dt

        f[14] = np.nan_to_num(speed[KP.L_ANKLE])
        f[15] = np.nan_to_num(speed[KP.R_ANKLE])

        # Apparent height collapses when someone is knocked down.
        ys = s.xy_px[:, 1]
        if np.isfinite(ys).any():
            f[16] = float(np.nanmax(ys) - np.nanmin(ys)) / s.torso_len
        f[17] = float(np.nanmean(s.conf))

        return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class TrackStore:
    """Owns one `PersonTracker` per live track id and evicts dead ones.

    Eviction matters: tracker ids are recycled by ByteTrack after a track is
    lost, and inheriting a stale filter would hand a brand-new person the
    velocity history of whoever previously held that id.
    """

    def __init__(self, max_age_s: float = 2.0) -> None:
        self._trackers: dict[int, PersonTracker] = {}
        self.max_age_s = max_age_s

    def update(self, people: list[Person], t: float) -> dict[int, PersonState]:
        states: dict[int, PersonState] = {}
        for p in people:
            tr = self._trackers.get(p.track_id)
            if tr is None or t - tr.last_seen_t > self.max_age_s:
                tr = PersonTracker(p.track_id)
                self._trackers[p.track_id] = tr
            states[p.track_id] = tr.update(p, t)

        for tid in [k for k, v in self._trackers.items() if t - v.last_seen_t > self.max_age_s]:
            del self._trackers[tid]
        return states

    def reset(self) -> None:
        self._trackers.clear()
