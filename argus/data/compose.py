"""Compose single-person motion capture into two-person dyads.

Why this is needed
------------------
Mocap supplies the kinematics NTU cannot: real strikes at real speed, with
frame-exact onsets (D17). But almost all of it is single-person, and Argus
classifies *pairs*. A punch thrown at empty air produces no dyad at all.

Why it must be done carefully
-----------------------------
Naively overlaying two animations produces a punch that stops 30 cm short of a
stationary target, or one that passes through a head. A model trained on that
learns geometry no body can produce, and the relational features -- wrist-to-head
distance and its rate, which are our strongest signals -- would be learned from
fiction.

So placement is *solved*, not assumed: the defender is positioned so the
attacker's striking limb arrives at their head or torso at the frame of peak
limb speed, and every composition is then verified against a contact tolerance.
Compositions that fail verification are discarded rather than silently kept.

Ground truth
------------
The Rokoko pack's `KnockOut_Winner`/`KnockOut_Loser` are a genuine matched pair
already sharing a world frame (measured: inter-hip distance 1.07-3.61 torso
lengths, and the winner faces the loser at cos 0.97). They are used both as a
real dyad and as the reference the composer is validated against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from argus.core.schema import KP
from argus.data.mocap import MocapClip, strike_onset

#: Limbs that can deliver a strike.
STRIKE_LIMBS = (KP.L_WRIST, KP.R_WRIST, KP.L_ANKLE, KP.R_ANKLE)

#: Joints a strike may plausibly be aimed at.
TARGET_JOINTS = (KP.NOSE, KP.L_SHOULDER, KP.R_SHOULDER)


@dataclass(slots=True)
class Dyad:
    """Two people in one world frame."""

    xyz: np.ndarray          # (T, 2, 13, 3)
    t: np.ndarray            # (T,)
    action: str
    label: int
    name: str
    onset_frame: int | None  # frame-exact, the reason mocap matters (D9)
    contact_distance_tl: float | None = None
    composed: bool = True    # False for genuine matched pairs

    @property
    def torso_length(self) -> float:
        sh = self.xyz[:, :, [KP.L_SHOULDER, KP.R_SHOULDER]].mean(2)
        hp = self.xyz[:, :, [KP.L_HIP, KP.R_HIP]].mean(2)
        return float(np.median(np.linalg.norm(sh - hp, axis=-1)))


def facing_vector(xyz: np.ndarray) -> np.ndarray:
    """Horizontal direction each frame's body faces. `xyz` is (T, 13, 3), Y-up.

    Derived as the horizontal normal to the shoulder line. The sign was fixed
    empirically rather than reasoned about: on the matched KnockOut pair this
    convention gives winner-faces-loser at cos 0.97, the opposite sign -0.97.
    """
    sh = xyz[:, KP.R_SHOULDER] - xyz[:, KP.L_SHOULDER]
    f = np.stack([sh[:, 2], np.zeros(len(sh)), -sh[:, 0]], axis=-1)
    n = np.linalg.norm(f, axis=-1, keepdims=True)
    return np.divide(f, n, out=np.zeros_like(f), where=n > 1e-6)


def _yaw(xyz: np.ndarray, radians: float, about: np.ndarray) -> np.ndarray:
    """Rotate about the world Y (up) axis, around a pivot point."""
    c, s = np.cos(radians), np.sin(radians)
    p = xyz - about
    out = np.empty_like(p)
    out[..., 0] = p[..., 0] * c + p[..., 2] * s
    out[..., 1] = p[..., 1]
    out[..., 2] = -p[..., 0] * s + p[..., 2] * c
    return out + about


def mid_hip(xyz: np.ndarray) -> np.ndarray:
    return xyz[..., [KP.L_HIP, KP.R_HIP], :].mean(-2)


@dataclass(slots=True)
class Apex:
    """The instant a strike is most committed."""

    frame: int
    limb: int
    position: np.ndarray   # world position of the limb at that frame
    speed_tl: float


def strike_candidates(clip: MocapClip, top_k: int = 12, min_speed_tl: float = 4.0) -> list[Apex]:
    """Candidate strike instants, fastest first.

    The single fastest frame is a poor choice on its own. A punch can travel
    across the body, so anchoring a target to that one wrist position often
    places the defender off to the attacker's side -- measured against the
    matched KnockOut pair, that gave a facing cosine of 0.59 where the genuine
    capture has 0.97. Offering several candidates lets the caller pick the strike
    that yields a plausible confrontation rather than merely the fastest one.
    """
    if len(clip.t) < 3:
        return []
    dt = float(np.median(np.diff(clip.t)))
    tl = clip.torso_length
    if tl <= 0:
        return []

    speeds = np.linalg.norm(
        np.gradient(clip.xyz[:, list(STRIKE_LIMBS)], dt, axis=0), axis=-1
    ) / tl                                    # (T, n_limbs)
    if not np.isfinite(speeds).any():
        return []

    flat = np.argsort(speeds, axis=None)[::-1]
    out: list[Apex] = []
    seen: set[tuple[int, int]] = set()
    for idx in flat:
        frame, limb_idx = np.unravel_index(int(idx), speeds.shape)
        speed = float(speeds[frame, limb_idx])
        if speed < min_speed_tl or len(out) >= top_k:
            break
        # Collapse frames belonging to the same swing; adjacent frames of one
        # punch are not distinct candidates.
        key = (int(frame) // 6, int(limb_idx))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Apex(
                frame=int(frame),
                limb=int(STRIKE_LIMBS[limb_idx]),
                position=clip.xyz[frame, STRIKE_LIMBS[limb_idx]].copy(),
                speed_tl=speed,
            )
        )
    return out


def strike_apex(clip: MocapClip) -> Apex | None:
    """Fastest strike instant, or None if the clip contains no strike."""
    c = strike_candidates(clip, top_k=1, min_speed_tl=0.0)
    return c[0] if c else None


def place(
    xyz: np.ndarray,
    frame: int,
    anchor_joint: int,
    anchor_to: np.ndarray,
    face_toward: np.ndarray,
) -> np.ndarray:
    """Rotate a person to face a point, then translate an anchor joint onto a target.

    Order matters: rotating about the body's own hip moves every other joint, so
    translating first would leave the anchor somewhere else entirely.
    """
    pivot = mid_hip(xyz[frame])
    want = face_toward - pivot
    want[1] = 0.0
    n = float(np.linalg.norm(want))
    if n < 1e-6:
        rotated = xyz.copy()
    else:
        want /= n
        have = facing_vector(xyz)[frame]
        # Signed angle from `have` to `want` about the Y axis.
        angle = np.arctan2(
            have[2] * want[0] - have[0] * want[2],
            have[0] * want[0] + have[2] * want[2],
        )
        rotated = _yaw(xyz, angle, pivot)

    return rotated + (anchor_to - rotated[frame, anchor_joint])


def compose_strike_dyad(
    attacker: MocapClip,
    defender: MocapClip,
    *,
    action: str | None = None,
    target_joint: int = KP.NOSE,
    max_contact_tl: float = 0.55,
    min_facing_cos: float = 0.5,
    name: str | None = None,
) -> Dyad | None:
    """Place `defender` so the attacker's strike lands on `target_joint`.

    Returns None when the geometry cannot be made plausible -- a failed
    composition is discarded, never kept with a note. Training on a punch that
    stops short teaches the model a relationship that does not exist in any real
    footage it will ever see.

    Args:
        max_contact_tl: Tolerated distance between the striking limb and the
            target at apex, in torso-lengths. Default matches the strike
            predictor's hit radius, itself derived from head width.
        min_facing_cos: The attacker must end up meaningfully squared up to the
            defender. Without this the solver happily places a target wherever a
            cross-body swing finished, producing a confrontation geometry no
            real fight exhibits. The genuine matched pair measures 0.97.
    """
    n = min(len(attacker.t), len(defender.t))
    if n < 8:
        return None
    a_xyz = attacker.xyz[:n].copy()
    d_xyz = defender.xyz[:n].copy()
    scale = 0.5 * (attacker.torso_length + defender.torso_length)

    best: tuple[float, Dyad] | None = None
    for apex in strike_candidates(attacker):
        frame = min(apex.frame, n - 1)
        placed = place(
            d_xyz,
            frame=frame,
            anchor_joint=target_joint,
            anchor_to=apex.position,
            face_toward=mid_hip(a_xyz[frame]),
        )

        contact = float(
            np.linalg.norm(placed[frame, target_joint] - a_xyz[frame, apex.limb])
        ) / scale
        if contact > max_contact_tl:
            continue

        # A solved contact can still be nonsense if the bodies interpenetrate,
        # which happens when the defender's animation walks them through the
        # attacker.
        dist = np.linalg.norm(mid_hip(a_xyz) - mid_hip(placed), axis=-1) / scale
        if float(np.median(dist)) < 0.6:
            continue

        toward = mid_hip(placed) - mid_hip(a_xyz)
        norm = np.linalg.norm(toward, axis=-1, keepdims=True)
        toward = np.divide(toward, norm, out=np.zeros_like(toward), where=norm > 1e-6)
        facing_cos = float(np.median((facing_vector(a_xyz) * toward).sum(-1)))
        if facing_cos < min_facing_cos:
            continue

        if best is None or facing_cos > best[0]:
            onset = strike_onset(attacker)
            best = (
                facing_cos,
                Dyad(
                    xyz=np.stack([a_xyz, placed], axis=1).astype(np.float32),
                    t=attacker.t[:n].copy(),
                    action=action or attacker.action,
                    label=attacker.label,
                    name=name or f"{attacker.name}+{defender.name}",
                    onset_frame=onset if onset is not None and onset < n else None,
                    contact_distance_tl=contact,
                ),
            )

    return best[1] if best else None


#: Minimum wrist-to-head clearance a *composed negative* must maintain, in
#: torso-lengths. Calibrated against genuine benign captures, which sit at
#: 0.50-0.88 TL (CMU native interaction / at-play / idle), versus real strikes
#: at 0.00-0.09 TL.
MIN_BENIGN_CLEARANCE_TL = 0.55


def limb_clearance(xyz: np.ndarray, scale: float) -> float:
    """Closest any wrist gets to the other person's head, in torso-lengths.

    A composed "negative" must be verified, not assumed. Placing a bystander to
    one side of an actor is not enough: the actor walks and turns, and a wide
    swing reaches across. Measured on the first attempt at object-directed
    negatives, `kick_object` and `push_object` both reached **0.00 TL** with a
    wrist closing at 8.9 TL/s -- geometrically a strike, labelled benign. Training
    on that teaches the model that a fist arriving at a head is harmless.
    """
    a, b = xyz[:, 0], xyz[:, 1]
    best = np.inf
    for src, dst in ((a, b), (b, a)):
        head = dst[:, KP.NOSE]
        bad = ~np.isfinite(head).all(-1)
        if bad.all():
            continue
        for w in (KP.L_WRIST, KP.R_WRIST):
            d = np.linalg.norm(src[:, w] - head, axis=-1) / scale
            d = d[np.isfinite(d) & ~bad]
            if len(d):
                best = min(best, float(d.min()))
    return best


def compose_benign_dyad(
    a: MocapClip,
    b: MocapClip,
    *,
    separation_tl: float = 2.2,
    action: str | None = None,
    name: str | None = None,
) -> Dyad | None:
    """Two people facing each other at conversational distance.

    The negatives matter as much as the positives: our worst measured failure is
    `high_five` at 25%, and the model has never seen two people close together,
    facing each other, moving fast, and not fighting.
    """
    n = min(len(a.t), len(b.t))
    if n < 8:
        return None
    a_xyz = a.xyz[:n].copy()
    b_xyz = b.xyz[:n].copy()

    scale = 0.5 * (a.torso_length + b.torso_length)
    origin = mid_hip(a_xyz[0])
    ahead = facing_vector(a_xyz)[0]
    target = origin + ahead * separation_tl * scale

    placed = place(
        b_xyz, frame=0, anchor_joint=KP.L_HIP,
        anchor_to=target + (b_xyz[0, KP.L_HIP] - mid_hip(b_xyz[0])),
        face_toward=origin,
    )
    stacked = np.stack([a_xyz, placed], axis=1).astype(np.float32)

    # Verify, do not assume. A pair placed at a benign distance can still have a
    # wrist swing into the other's head once both animations play out.
    if limb_clearance(stacked, scale) < MIN_BENIGN_CLEARANCE_TL:
        return None

    return Dyad(
        xyz=stacked,
        t=a.t[:n].copy(),
        action=action or f"{a.action}_pair",
        label=0,
        name=name or f"{a.name}+{b.name}",
        onset_frame=None,
    )


def native_dyad(a: MocapClip, b: MocapClip, action: str, label: int, name: str) -> Dyad | None:
    """Wrap a pair already sharing a world frame -- no placement solved.

    Only valid for genuinely matched captures. Verified by checking the pair
    stays within striking range; two clips that merely happen to be near the
    origin would pass no such test.
    """
    n = min(len(a.t), len(b.t))
    if n < 8:
        return None
    scale = 0.5 * (a.torso_length + b.torso_length)
    dist = np.linalg.norm(mid_hip(a.xyz[:n]) - mid_hip(b.xyz[:n]), axis=-1) / scale
    if float(dist.min()) > 6.0 or float(dist.max()) > 20.0:
        return None
    return Dyad(
        xyz=np.stack([a.xyz[:n], b.xyz[:n]], axis=1).astype(np.float32),
        t=a.t[:n].copy(),
        action=action,
        label=label,
        name=name,
        onset_frame=strike_onset(a),
        contact_distance_tl=float(dist.min()),
        composed=False,
    )
