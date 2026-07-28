"""Canonical data contract for the Argus detection engine.

Everything upstream (pose backends, dataset converters) produces these types and
everything downstream (feature extraction, models, eval) consumes them. If a
change here is needed, it is a deliberate versioned change -- not a local patch.

Coordinate conventions
----------------------
Raw keypoints arrive in *pixel* coordinates. They are never fed to a model in
that form. `normalize.py` converts them to a per-person local frame:

    origin = mid-hip
    scale  = torso length = ||mid_shoulder - mid_hip||

Distances expressed in torso-lengths are approximately invariant to depth,
camera height and focal length, which is what makes a single model transfer
across cameras it has never seen. Rotation is deliberately *not* normalized:
body orientation carries the "squared up vs walking side by side" signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# Keypoints
# --------------------------------------------------------------------------
class KP(IntEnum):
    """Argus's 13-point skeleton, a subset of COCO-17.

    Eyes and ears are dropped: high jitter, no kinetic content. Knees and
    ankles are kept -- kicks and knockdowns are invisible without them, and a
    fall is one of the strongest corroborating signals we have.
    """

    NOSE = 0
    L_SHOULDER = 1
    R_SHOULDER = 2
    L_ELBOW = 3
    R_ELBOW = 4
    L_WRIST = 5
    R_WRIST = 6
    L_HIP = 7
    R_HIP = 8
    L_KNEE = 9
    R_KNEE = 10
    L_ANKLE = 11
    R_ANKLE = 12


NUM_KP = len(KP)

#: Gather-index that maps a COCO-17 keypoint array to Argus's 13.
COCO17_TO_ARGUS13 = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.int64)

WRISTS = (KP.L_WRIST, KP.R_WRIST)
ANKLES = (KP.L_ANKLE, KP.R_ANKLE)
SHOULDERS = (KP.L_SHOULDER, KP.R_SHOULDER)
HIPS = (KP.L_HIP, KP.R_HIP)

#: Bones, for rendering and for limb-length sanity checks.
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (KP.NOSE, KP.L_SHOULDER), (KP.NOSE, KP.R_SHOULDER),
    (KP.L_SHOULDER, KP.R_SHOULDER),
    (KP.L_SHOULDER, KP.L_ELBOW), (KP.L_ELBOW, KP.L_WRIST),
    (KP.R_SHOULDER, KP.R_ELBOW), (KP.R_ELBOW, KP.R_WRIST),
    (KP.L_SHOULDER, KP.L_HIP), (KP.R_SHOULDER, KP.R_HIP),
    (KP.L_HIP, KP.R_HIP),
    (KP.L_HIP, KP.L_KNEE), (KP.L_KNEE, KP.L_ANKLE),
    (KP.R_HIP, KP.R_KNEE), (KP.R_KNEE, KP.R_ANKLE),
)


# --------------------------------------------------------------------------
# Per-frame observations
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Person:
    """One tracked person in one frame.

    Attributes:
        track_id: Stable across frames. Assigned by the tracker, not the detector.
        xy: (NUM_KP, 2) float32 pixel coordinates.
        conf: (NUM_KP,) float32 per-keypoint confidence in [0, 1].
        bbox: (x1, y1, x2, y2) in pixels.
    """

    track_id: int
    xy: np.ndarray
    conf: np.ndarray
    bbox: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.xy.shape != (NUM_KP, 2):
            raise ValueError(f"xy must be ({NUM_KP}, 2), got {self.xy.shape}")
        if self.conf.shape != (NUM_KP,):
            raise ValueError(f"conf must be ({NUM_KP},), got {self.conf.shape}")

    @property
    def mid_hip(self) -> np.ndarray:
        return (self.xy[KP.L_HIP] + self.xy[KP.R_HIP]) * 0.5

    @property
    def mid_shoulder(self) -> np.ndarray:
        return (self.xy[KP.L_SHOULDER] + self.xy[KP.R_SHOULDER]) * 0.5

    @property
    def torso_length(self) -> float:
        """The universal scale unit. Floored to keep it out of denominators."""
        return max(float(np.linalg.norm(self.mid_shoulder - self.mid_hip)), MIN_TORSO_PX)


@dataclass(slots=True)
class Frame:
    """All people observed at one instant, plus the clock.

    `t` is seconds since stream start and is the *only* time source downstream.
    Deriving velocity from frame index breaks the moment a frame drops, and
    dropped frames are the normal case on real RTSP.
    """

    index: int
    t: float
    people: list[Person] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def by_id(self) -> dict[int, Person]:
        return {p.track_id: p for p in self.people}


# --------------------------------------------------------------------------
# Engine output
# --------------------------------------------------------------------------
class Tier(IntEnum):
    """Escalation tiers. Only TIER2 and above ever reach a human.

    TIER1 exists to *prime* the system -- it starts the pre-roll buffer and
    lowers the TIER2 confirmation threshold. It is deliberately never allowed
    to raise an alert on its own: pre-fight posture is far too common for its
    precision to survive real base rates.
    """

    NORMAL = 0
    WATCH = 1
    IMMINENT = 2
    CONFIRMED = 3


@dataclass(slots=True)
class DyadVerdict:
    """Model output for one pair of people over one temporal window."""

    track_a: int
    track_b: int
    p_now: float            # violence occurring in the observed window
    p_anticipate: float     # violence expected in the next ~3s
    fast_path: bool         # ballistic strike-imminent geometry triggered
    tier: Tier


# --------------------------------------------------------------------------
# Tunables that several modules must agree on
# --------------------------------------------------------------------------
#: Smallest torso we will accept at all. Measured, not guessed: keypoint
#: localization error was benchmarked against full-resolution reference across a
#: downscale sweep, expressed in torso-lengths, and compared against the 0.6 TL
#: a wrist travels between frames during a 9 TL/s punch at 15 fps.
#:
#:      torso px   kp error (TL)   punch SNR
#:         106         0.011           56
#:          71         0.012           52
#:          53         0.022           27
#:          36         0.031           19
#:          18         0.061           10
#:
#: Detection itself survives to ~18 px, but precision degrades sharply below
#: ~25 px, where jitter starts to consume the signal the strike predictor reads.
MIN_TORSO_PX = 24.0

#: Above this, features are trustworthy at full confidence. Between MIN and
#: GOOD, a dyad is admitted but flagged degraded -- the engine should require a
#: longer confirmation window rather than discard a distant fight outright.
GOOD_TORSO_PX = 48.0

#: Below this, keypoints are treated as missing and imputed.
MIN_KP_CONF = 0.30
#: Dyads further apart than this (in torso-lengths) are pruned before inference.
DYAD_MAX_DIST_TL = 4.0
#: Temporal window fed to the model.
WINDOW_FRAMES = 24
TARGET_FPS = 15.0
