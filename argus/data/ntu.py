"""NTU RGB+D 120 -> Argus clips, for the two-person *mutual action* subset.

Why NTU is our highest-value source
-----------------------------------
It is the only large public set that gives us labelled two-person interactions
*with skeletons already annotated*, and -- the part that actually matters -- it
gives us hard negatives that look almost exactly like the positives. Punch,
kick, push and knock-over sit alongside hug, handshake, high-five, pat-on-back
and give-object, performed by the same subjects in the same room. A violence
model that has only seen "two people close together = fight" dies on real CCTV;
these classes are the antidote.

What has to be fixed on the way in
----------------------------------
1. **Viewpoint.** NTU's three Kinects sit at subject height (angles -45/0/+45,
   Shahroudy et al. CVPR 2016 Sec. 3). CCTV is mounted high and looks down. We
   therefore ignore NTU's own 2D projections entirely and re-render the 3D
   joints from synthetic CCTV-like cameras -- see `argus.data.reproject`.
2. **Skeleton topology.** Kinect gives 25 joints, Argus wants 13. See
   `NTU25_TO_ARGUS13` and `JOINT_MAPPING_NOTES`.
3. **Junk bodies.** The Kinect SDK spawns spurious short-lived skeletons. See
   `select_bodies`.

Verified against primary sources
--------------------------------
* Action names A001-A120: https://github.com/shahroudy/NTURGB-D README.
* 25-joint ordering: NTU RGB+D paper (arXiv:1604.02808) Figure 1 caption.
* `.skeleton` field layout: the official Matlab reader,
  `NTURGB-D/Matlab/read_skeleton_file.m`.
* Filename grammar `SsssCcccPpppRrrrAaaa`: the same README.
* Kinect camera space (X to the sensor's *left*, Y up, Z out, 1 unit = 1 m):
  Microsoft `CameraSpacePoint` / "Coordinate Spaces" documentation.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np

from argus.data.clip import Clip, harmonize, pad_people
from argus.data.reproject import ViewSpec, fit_projection_to_frame, reproject, sample_views

log = logging.getLogger(__name__)

SOURCE: Final[str] = "ntu120"

#: Kinect v2 records at 30 Hz, and NTU's RGB/skeleton streams are frame-aligned.
NTU_FPS: Final[float] = 30.0

# --------------------------------------------------------------------------
# Action taxonomy
# --------------------------------------------------------------------------
#: A001-A120 exactly as published in the official NTURGB-D README.
NTU_ACTION_LABELS: Final[dict[int, str]] = {
    1: "drink water", 2: "eat meal/snack", 3: "brushing teeth", 4: "brushing hair",
    5: "drop", 6: "pickup", 7: "throw", 8: "sitting down",
    9: "standing up (from sitting position)", 10: "clapping", 11: "reading",
    12: "writing", 13: "tear up paper", 14: "wear jacket", 15: "take off jacket",
    16: "wear a shoe", 17: "take off a shoe", 18: "wear on glasses",
    19: "take off glasses", 20: "put on a hat/cap", 21: "take off a hat/cap",
    22: "cheer up", 23: "hand waving", 24: "kicking something",
    25: "reach into pocket", 26: "hopping (one foot jumping)", 27: "jump up",
    28: "make a phone call/answer phone", 29: "playing with phone/tablet",
    30: "typing on a keyboard", 31: "pointing to something with finger",
    32: "taking a selfie", 33: "check time (from watch)",
    34: "rub two hands together", 35: "nod head/bow", 36: "shake head",
    37: "wipe face", 38: "salute", 39: "put the palms together",
    40: "cross hands in front (say stop)", 41: "sneeze/cough", 42: "staggering",
    43: "falling", 44: "touch head (headache)",
    45: "touch chest (stomachache/heart pain)", 46: "touch back (backache)",
    47: "touch neck (neckache)", 48: "nausea or vomiting condition",
    49: "use a fan (with hand or paper)/feeling warm",
    50: "punching/slapping other person", 51: "kicking other person",
    52: "pushing other person", 53: "pat on back of other person",
    54: "point finger at the other person", 55: "hugging other person",
    56: "giving something to other person", 57: "touch other person's pocket",
    58: "handshaking", 59: "walking towards each other",
    60: "walking apart from each other", 61: "put on headphone",
    62: "take off headphone", 63: "shoot at the basket", 64: "bounce ball",
    65: "tennis bat swing", 66: "juggling table tennis balls", 67: "hush (quite)",
    68: "flick hair", 69: "thumb up", 70: "thumb down", 71: "make ok sign",
    72: "make victory sign", 73: "staple book", 74: "counting money",
    75: "cutting nails", 76: "cutting paper (using scissors)",
    77: "snapping fingers", 78: "open bottle", 79: "sniff (smell)",
    80: "squat down", 81: "toss a coin", 82: "fold paper", 83: "ball up paper",
    84: "play magic cube", 85: "apply cream on face", 86: "apply cream on hand back",
    87: "put on bag", 88: "take off bag", 89: "put something into a bag",
    90: "take something out of a bag", 91: "open a box", 92: "move heavy objects",
    93: "shake fist", 94: "throw up cap/hat", 95: "hands up (both hands)",
    96: "cross arms", 97: "arm circles", 98: "arm swings",
    99: "running on the spot", 100: "butt kicks (kick backward)",
    101: "cross toe touch", 102: "side kick", 103: "yawn", 104: "stretch oneself",
    105: "blow nose", 106: "hit other person with something",
    107: "wield knife towards other person",
    108: "knock over other person (hit with body)",
    109: "grab other person's stuff", 110: "shoot at other person with a gun",
    111: "step on foot", 112: "high-five", 113: "cheers and drink",
    114: "carry something with other person", 115: "take a photo of other person",
    116: "follow other person", 117: "whisper in other person's ear",
    118: "exchange things with other person", 119: "support somebody with hand",
    120: "finger-guessing game (playing rock-paper-scissors)",
}

#: The 26 two-person classes: A050-A060 from NTU RGB+D 60, A106-A120 added in 120.
#: 11 + 15 = 26, which matches the "26 mutual actions" figure the ROSE Lab and the
#: NTU-120 paper both quote -- a useful independent check that the split is right.
NTU_MUTUAL_ACTIONS: Final[frozenset[int]] = frozenset(range(50, 61)) | frozenset(range(106, 121))


class ActionMapping(NamedTuple):
    """How one NTU class lands in Argus's taxonomy."""

    action: str
    label: int


#: NTU class -> (Argus fine-grained action, binary violence label).
#:
#: `label` follows a deliberately narrow definition: 1 means physical force
#: directed at a person's body (or a weapon aimed at them). Property crime,
#: intimidation and horseplay are 0 -- they are exactly the near-misses we need
#: as negatives, and folding them into the positive class is how a detector
#: learns to alarm on someone snatching a bag.
NTU_TO_ARGUS: Final[dict[int, ActionMapping]] = {
    50: ActionMapping("punch", 1),
    51: ActionMapping("kick", 1),
    52: ActionMapping("push", 1),
    53: ActionMapping("pat_back", 0),
    54: ActionMapping("point_finger", 0),
    55: ActionMapping("hug", 0),
    56: ActionMapping("give_object", 0),
    57: ActionMapping("touch_pocket", 0),
    58: ActionMapping("handshake", 0),
    59: ActionMapping("walk_towards", 0),
    60: ActionMapping("walk_apart", 0),
    106: ActionMapping("hit_with_object", 1),
    107: ActionMapping("wield_knife", 1),
    108: ActionMapping("knock_over", 1),
    109: ActionMapping("grab_stuff", 0),
    110: ActionMapping("aim_gun", 1),
    111: ActionMapping("step_on_foot", 0),
    112: ActionMapping("high_five", 0),
    113: ActionMapping("cheers_drink", 0),
    114: ActionMapping("carry_together", 0),
    115: ActionMapping("take_photo", 0),
    116: ActionMapping("follow", 0),
    117: ActionMapping("whisper", 0),
    118: ActionMapping("exchange_object", 0),
    119: ActionMapping("support_person", 0),
    120: ActionMapping("finger_guess", 0),
}

#: Classes whose binary label is a judgement call rather than an obvious fact.
#: Revisit these before quoting a headline accuracy number; override them with
#: `NtuConfig.label_overrides` if the deployment's definition differs.
#:
#: * 107 aim/wield knife, 110 aim gun -- threat, no contact. Called violent
#:   because an operator absolutely wants that alert.
#: * 109 grab other person's stuff -- theft, physical but not assault. Called
#:   non-violent.
#: * 111 step on foot -- contact, but incidental/comic in NTU's staging.
#: * 52 push vs 108 knock-over -- both violent, but push shades into jostling.
AMBIGUOUS_NTU_ACTIONS: Final[frozenset[int]] = frozenset({52, 107, 109, 110, 111})


# --------------------------------------------------------------------------
# Joints
# --------------------------------------------------------------------------
#: 1-indexed in the paper; this tuple is 0-indexed. From arXiv:1604.02808 Fig. 1.
NTU25_JOINT_NAMES: Final[tuple[str, ...]] = (
    "spine_base", "spine_mid", "neck", "head",
    "l_shoulder", "l_elbow", "l_wrist", "l_hand",
    "r_shoulder", "r_elbow", "r_wrist", "r_hand",
    "l_hip", "l_knee", "l_ankle", "l_foot",
    "r_hip", "r_knee", "r_ankle", "r_foot",
    "spine_shoulder", "l_hand_tip", "l_thumb", "r_hand_tip", "r_thumb",
)
NUM_NTU_JOINTS: Final[int] = len(NTU25_JOINT_NAMES)

#: Gather-index mapping a (..., 25, C) NTU array to Argus's 13, in `KP` order.
#: 12 of the 13 are exact one-to-one correspondences; only NOSE is approximate.
NTU25_TO_ARGUS13: Final[np.ndarray] = np.array(
    [
        3,   # KP.NOSE       <- head            (approximate, see notes)
        4,   # KP.L_SHOULDER <- l_shoulder
        8,   # KP.R_SHOULDER <- r_shoulder
        5,   # KP.L_ELBOW    <- l_elbow
        9,   # KP.R_ELBOW    <- r_elbow
        6,   # KP.L_WRIST    <- l_wrist
        10,  # KP.R_WRIST    <- r_wrist
        12,  # KP.L_HIP      <- l_hip
        16,  # KP.R_HIP      <- r_hip
        13,  # KP.L_KNEE     <- l_knee
        17,  # KP.R_KNEE     <- r_knee
        14,  # KP.L_ANKLE    <- l_ankle
        18,  # KP.R_ANKLE    <- r_ankle
    ],
    dtype=np.int64,
)

JOINT_MAPPING_NOTES: Final[str] = """\
Argus joints with no exact NTU counterpart
-----------------------------------------
NOSE  -- NTU has no facial landmark. The nearest joint is `head` (index 3),
         which the Kinect SDK places at the *centroid of the head*, roughly
         5-10 cm behind and above where COCO's nose sits on a forward-facing
         subject. We use `head` directly and accept the offset rather than
         extrapolating a fake nose from head/neck, because the extrapolation
         direction depends on gaze, which Kinect does not report. Consequence:
         NTU-derived NOSE is systematically less protruding than YOLO-derived
         NOSE. Argus only uses NOSE for coarse head position and facing, both of
         which survive this; do not build a fine head-orientation feature on it.

Everything else is one-to-one
-----------------------------
Shoulders, elbows, wrists, hips, knees and ankles all have a direct Kinect
counterpart at the same anatomical site. NTU's `l_*` is the subject's
anatomical left, and so is COCO's `left_*`, so no side swap is needed.

NTU joints deliberately dropped
-------------------------------
spine_base, spine_mid, spine_shoulder, neck, hands, hand tips, thumbs, feet.
Argus's 13 is a strict subset of COCO-17 because our other source of truth is a
COCO-trained pose model; adding joints that only NTU can supply would produce
features that silently degrade on live video.
"""

#: Kinect joint tracking states -> confidence. Kinect reports 0 NotTracked,
#: 1 Inferred (position guessed from neighbours), 2 Tracked (directly observed).
#: 0.5 for Inferred is a deliberate stand-in: it is above `MIN_KP_CONF` so the
#: joint is used, but low enough to be down-weighted if we ever weight by conf.
TRACKING_STATE_TO_CONF: Final[dict[int, float]] = {0: 0.0, 1: 0.5, 2: 1.0}


# --------------------------------------------------------------------------
# Filenames
# --------------------------------------------------------------------------
_NAME_RE = re.compile(
    r"^S(?P<setup>\d{3})C(?P<camera>\d{3})P(?P<subject>\d{3})"
    r"R(?P<replication>\d{3})A(?P<action>\d{3})$"
)


@dataclass(frozen=True, slots=True)
class NtuSampleId:
    """A parsed `SsssCcccPpppRrrrAaaa` sample identifier."""

    setup: int
    camera: int
    subject: int
    replication: int
    action: int

    @property
    def name(self) -> str:
        return (
            f"S{self.setup:03d}C{self.camera:03d}P{self.subject:03d}"
            f"R{self.replication:03d}A{self.action:03d}"
        )

    @property
    def group_id(self) -> str:
        """Leakage group: the same take seen by NTU's three cameras.

        Camera is dropped because C001/C002/C003 are three simultaneous
        recordings of one physical performance -- putting two of them either
        side of a train/test boundary would leak outright.
        """
        return (
            f"S{self.setup:03d}P{self.subject:03d}"
            f"R{self.replication:03d}A{self.action:03d}"
        )


def parse_ntu_filename(name: str | Path) -> NtuSampleId:
    """Parse `S001C002P003R002A013` (with or without extension/directories).

    Args:
        name: A sample id, filename, or full path.

    Returns:
        The parsed `NtuSampleId`.

    Raises:
        ValueError: If the stem does not match the official grammar.
    """
    stem = Path(name).stem
    m = _NAME_RE.match(stem)
    if m is None:
        raise ValueError(
            f"{stem!r} is not an NTU sample id (expected SsssCcccPpppRrrrAaaa)"
        )
    g = m.groupdict()
    return NtuSampleId(
        setup=int(g["setup"]),
        camera=int(g["camera"]),
        subject=int(g["subject"]),
        replication=int(g["replication"]),
        action=int(g["action"]),
    )


def load_missing_skeleton_list(path: str | Path) -> set[str]:
    """Read NTU's `*_samples_with_missing_skeletons.txt` into a set of sample ids.

    The published files carry two lines of prose before the ids; anything that
    does not look like a sample id is ignored, so either the NTU-60 or the
    NTU-120 list parses.

    Args:
        path: Path to the downloaded list.

    Returns:
        Sample ids to exclude, e.g. ``{"S001C002P005R002A008", ...}``.
    """
    out: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        stem = line.strip()
        if _NAME_RE.match(stem):
            out.add(stem)
    return out


# --------------------------------------------------------------------------
# .skeleton parsing
# --------------------------------------------------------------------------
#: Per-joint token count in the file: x y z depthX depthY colorX colorY
#: orientationW orientationX orientationY orientationZ trackingState.
_TOKENS_PER_JOINT: Final[int] = 12
#: Per-body header: bodyID, 6 ints, leanX, leanY, trackingState, jointCount.
_TOKENS_PER_BODY_HEADER: Final[int] = 11


@dataclass(slots=True)
class NtuSkeletonSequence:
    """A parsed `.skeleton` file, with bodies aligned into fixed slots.

    Attributes:
        xyz: (T, B, 25, 3) float32 Kinect camera-space metres, NaN where a body
            is not present in that frame.
        color_xy: (T, B, 25, 2) float32 NTU's own projection into the 1920x1080
            RGB frame. Kept for debugging only -- the pipeline re-renders from
            `xyz` instead, see the module docstring.
        depth_xy: (T, B, 25, 2) float32 projection into the 512x424 depth frame.
        tracking_state: (T, B, 25) int8, Kinect's per-joint 0/1/2.
        body_ids: (B,) int64 Kinect tracking ids, in first-appearance order.
        n_frames: T.
    """

    xyz: np.ndarray
    color_xy: np.ndarray
    depth_xy: np.ndarray
    tracking_state: np.ndarray
    body_ids: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def n_bodies(self) -> int:
        return int(self.xyz.shape[1])


class _TokenReader:
    """Sequential whitespace-token reader.

    The `.skeleton` format is a flat stream of whitespace-separated numbers with
    no delimiters or line structure that a parser can rely on -- the official
    Matlab reader just calls `fscanf` repeatedly. Tokenising once and walking a
    cursor mirrors that exactly and is ~100x faster than line-oriented parsing.
    """

    __slots__ = ("_tok", "_i", "_src")

    def __init__(self, text: str, src: str) -> None:
        self._tok = text.split()
        self._i = 0
        self._src = src

    def take(self, n: int) -> list[str]:
        if self._i + n > len(self._tok):
            raise ValueError(
                f"{self._src}: truncated at token {self._i}, wanted {n} more "
                f"but only {len(self._tok) - self._i} remain"
            )
        out = self._tok[self._i : self._i + n]
        self._i += n
        return out

    def int1(self) -> int:
        return int(float(self.take(1)[0]))

    @property
    def exhausted(self) -> bool:
        return self._i >= len(self._tok)

    @property
    def remaining(self) -> int:
        return len(self._tok) - self._i


def read_skeleton_file(path: str | Path, *, strict: bool = False) -> NtuSkeletonSequence:
    """Parse one NTU `.skeleton` file.

    Layout (from the official `read_skeleton_file.m`)::

        frameCount
        repeat frameCount times:
            bodyCount
            repeat bodyCount times:
                bodyID clippedEdges handLeftConfidence handLeftState
                handRightConfidence handRightState isRestricted leanX leanY
                trackingState
                jointCount                       # always 25
                repeat jointCount times:
                    x y z depthX depthY colorX colorY
                    orientationW orientationX orientationY orientationZ
                    trackingState

    Bodies are keyed by their Kinect `bodyID` and assigned a stable slot in
    first-appearance order, so a body that vanishes for a few frames and comes
    back keeps its slot. Frames where a body is absent are NaN.

    Args:
        path: The `.skeleton` file.
        strict: Raise if trailing tokens remain after the declared frame count.
            Off by default; a few released files have stray whitespace.

    Returns:
        The parsed `NtuSkeletonSequence`.

    Raises:
        ValueError: On a truncated file, a non-25 `jointCount`, or a negative
            frame/body count.
    """
    path = Path(path)
    r = _TokenReader(path.read_text(encoding="utf-8", errors="replace"), path.name)

    n_frames = r.int1()
    if n_frames < 0:
        raise ValueError(f"{path.name}: negative frameCount {n_frames}")

    slot_of: dict[int, int] = {}
    # frames[f] maps slot -> (xyz(25,3), color(25,2), depth(25,2), state(25,))
    frames: list[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []

    for f in range(n_frames):
        n_bodies = r.int1()
        if n_bodies < 0:
            raise ValueError(f"{path.name}: negative bodyCount {n_bodies} at frame {f}")
        per_frame: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for _ in range(n_bodies):
            header = r.take(_TOKENS_PER_BODY_HEADER)
            body_id = int(float(header[0]))
            joint_count = int(float(header[10]))
            if joint_count != NUM_NTU_JOINTS:
                raise ValueError(
                    f"{path.name}: frame {f} body {body_id} declares "
                    f"jointCount={joint_count}, expected {NUM_NTU_JOINTS}"
                )

            block = np.asarray(
                r.take(joint_count * _TOKENS_PER_JOINT), dtype=np.float64
            ).reshape(joint_count, _TOKENS_PER_JOINT)

            slot = slot_of.setdefault(body_id, len(slot_of))
            per_frame[slot] = (
                block[:, 0:3].astype(np.float32),    # x, y, z
                block[:, 5:7].astype(np.float32),    # colorX, colorY
                block[:, 3:5].astype(np.float32),    # depthX, depthY
                block[:, 11].astype(np.int8),        # trackingState
            )
        frames.append(per_frame)

    if strict and not r.exhausted:
        raise ValueError(f"{path.name}: {r.remaining} unparsed tokens after {n_frames} frames")

    n_bodies_total = max(len(slot_of), 0)
    xyz = np.full((n_frames, n_bodies_total, NUM_NTU_JOINTS, 3), np.nan, np.float32)
    color = np.full((n_frames, n_bodies_total, NUM_NTU_JOINTS, 2), np.nan, np.float32)
    depth = np.full((n_frames, n_bodies_total, NUM_NTU_JOINTS, 2), np.nan, np.float32)
    state = np.zeros((n_frames, n_bodies_total, NUM_NTU_JOINTS), np.int8)

    for f, per_frame in enumerate(frames):
        for slot, (j_xyz, j_col, j_dep, j_state) in per_frame.items():
            xyz[f, slot] = j_xyz
            color[f, slot] = j_col
            depth[f, slot] = j_dep
            state[f, slot] = j_state

    body_ids = np.zeros(n_bodies_total, np.int64)
    for bid, slot in slot_of.items():
        body_ids[slot] = bid

    return NtuSkeletonSequence(
        xyz=xyz, color_xy=color, depth_xy=depth, tracking_state=state, body_ids=body_ids
    )


def select_bodies(
    seq: NtuSkeletonSequence,
    *,
    max_bodies: int = 2,
    min_valid_frames: int | None = None,
) -> np.ndarray:
    """Choose which body slots are real people.

    The Kinect SDK regularly emits extra skeletons -- a coat stand, a reflection,
    half of a subject re-detected under a new id. The official FAQ says the NTU
    authors resolved this by "measuring the amount of motion of their joints",
    and that is what we do, after first discarding bodies that barely exist.

    Args:
        seq: A parsed sequence.
        max_bodies: Keep at most this many slots. 2 for mutual actions.
        min_valid_frames: Drop bodies present in fewer frames than this. Defaults
            to ``max(2, 10% of the clip)``, which removes single-frame ghosts
            without touching a person who walks in halfway through.

    Returns:
        Slot indices to keep, sorted ascending (so first-appearance order is
        preserved). May be shorter than `max_bodies`, and may be empty if every
        body was rejected -- callers must handle that rather than assume 2.
    """
    if seq.n_bodies == 0:
        return np.zeros(0, np.int64)

    present = np.isfinite(seq.xyz).all(axis=-1).any(axis=-1)   # (T, B)
    valid_frames = present.sum(axis=0)                          # (B,)

    if min_valid_frames is None:
        min_valid_frames = max(2, int(0.1 * seq.n_frames))
    keep = np.flatnonzero(valid_frames >= min_valid_frames)
    if keep.size == 0:
        keep = np.flatnonzero(valid_frames > 0)
    if keep.size == 0:
        return np.zeros(0, np.int64)

    if keep.size > max_bodies:
        # Motion energy: total spread of every coordinate over time. A static
        # false positive scores near zero; a person doing anything scores high.
        with np.errstate(invalid="ignore"):
            energy = np.nansum(np.nanstd(seq.xyz[:, keep], axis=0), axis=(-2, -1))
        energy = np.nan_to_num(energy, nan=0.0)
        order = np.argsort(-energy, kind="stable")[:max_bodies]
        keep = np.sort(keep[order])

    return keep.astype(np.int64)


def ntu25_to_argus13(joints: np.ndarray) -> np.ndarray:
    """Gather the 13 Argus joints out of a 25-joint NTU array.

    Args:
        joints: (..., 25, C) array; C is 3 for xyz, 2 for a projection, or the
            trailing axis may be absent for per-joint scalars (..., 25).

    Returns:
        (..., 13, C) -- or (..., 13) -- in `argus.core.schema.KP` order.

    Raises:
        ValueError: If the joint axis is not 25 long.
    """
    arr = np.asarray(joints)
    if arr.shape and arr.shape[-1] == NUM_NTU_JOINTS:
        axis = -1
    elif arr.ndim >= 2 and arr.shape[-2] == NUM_NTU_JOINTS:
        axis = -2
    else:
        raise ValueError(
            f"expected a {NUM_NTU_JOINTS}-joint axis, got shape {arr.shape}"
        )
    return np.take(arr, NTU25_TO_ARGUS13, axis=axis)


def kinect_to_world(xyz: np.ndarray) -> np.ndarray:
    """Convert Kinect camera space to `argus.data.reproject`'s world frame.

    Kinect v2 camera space is right-handed with **X to the sensor's left**, Y up,
    Z out along the view direction, 1 unit = 1 m (Microsoft `CameraSpacePoint`
    docs). Our world frame is right-handed with X image-right, Y up, Z pointing
    back toward the default (azimuth 0, elevation 0) camera. Both flips are
    sign changes, and the pair preserves handedness -- which matters, because a
    single flip would mirror every skeleton and give the whole dataset the wrong
    chirality relative to YOLO-derived clips.

    Consequence: rendering at ``azimuth=0, elevation=0`` reproduces the original
    Kinect's viewpoint up to focal length. That is the anchor the tests use.

    Args:
        xyz: (..., 3) Kinect camera-space metres.

    Returns:
        (..., 3) float32 world coordinates.
    """
    arr = np.asarray(xyz, dtype=np.float32)
    if arr.shape[-1] != 3:
        raise ValueError(f"expected (..., 3), got {arr.shape}")
    return arr * np.array([-1.0, 1.0, -1.0], dtype=np.float32)


# --------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------
@dataclass(slots=True)
class NtuConfig:
    """Knobs for NTU -> Argus conversion.

    Attributes:
        n_views: Synthetic cameras rendered per source take. This is the
            multiplier on dataset size and the main viewpoint-gap defence.
        elevation_range: Degrees above horizontal. The default 15-45 spans the
            realistic range for a camera mounted 2.5-5 m up looking at people
            5-15 m away; NTU's own cameras are at roughly 0.
        azimuth_range: Degrees of horizontal orbit around the pair.
        roll_range: Image-plane roll, for installs that are not quite level.
        focal_range: Focal length in pixels, sampled per view.
        width: Output frame width in pixels.
        height: Output frame height in pixels.
        fit_to_frame: Rescale/translate each rendered clip so the action fills
            the frame. Applied once per clip, never per frame.
        max_people: Person-axis width. 2 for the mutual subset.
        include_actions: NTU class ids to convert. Defaults to the 26 mutual ones.
        label_overrides: NTU class id -> label, to override `NTU_TO_ARGUS`.
        fps: Clip frame rate written to the npz.
        seed: Base seed. Per-sample seeds are derived from it and the sample id,
            so a given take always renders the same views regardless of how many
            other files are in the directory or what order they are processed in.
        min_valid_frames: Passed to `select_bodies`.
        drop_single_person: Skip takes where fewer than two bodies survive
            selection. A mutual action with one skeleton is a broken recording.
    """

    n_views: int = 4
    elevation_range: tuple[float, float] = (15.0, 45.0)
    azimuth_range: tuple[float, float] = (-75.0, 75.0)
    roll_range: tuple[float, float] = (-6.0, 6.0)
    focal_range: tuple[float, float] = (700.0, 1100.0)
    width: int = 1280
    height: int = 720
    fit_to_frame: bool = True
    max_people: int = 2
    include_actions: frozenset[int] = NTU_MUTUAL_ACTIONS
    label_overrides: dict[int, int] = field(default_factory=dict)
    fps: float = NTU_FPS
    seed: int = 0
    min_valid_frames: int | None = None
    drop_single_person: bool = True

    def rng_for(self, sample: NtuSampleId) -> np.random.Generator:
        """Deterministic per-sample generator, independent of processing order."""
        key = (
            self.seed,
            sample.setup, sample.camera, sample.subject,
            sample.replication, sample.action,
        )
        return np.random.default_rng(np.array(key, dtype=np.uint64))


def action_for(ntu_action: int, cfg: NtuConfig | None = None) -> ActionMapping:
    """Look up the Argus action name and label for an NTU class id.

    Args:
        ntu_action: 1-based NTU class id, e.g. 50 for punching.
        cfg: If given, `cfg.label_overrides` takes precedence over the defaults.

    Returns:
        The `ActionMapping`.

    Raises:
        KeyError: If the class is not one of the 26 mutual actions. Single-person
            classes have no defined Argus mapping -- there is no dyad to score.
    """
    if ntu_action not in NTU_TO_ARGUS:
        name = NTU_ACTION_LABELS.get(ntu_action, "<unknown>")
        raise KeyError(
            f"A{ntu_action:03d} ({name}) is not a two-person mutual action; "
            f"Argus only converts {sorted(NTU_MUTUAL_ACTIONS)}"
        )
    mapping = NTU_TO_ARGUS[ntu_action]
    if cfg is not None and ntu_action in cfg.label_overrides:
        return ActionMapping(mapping.action, int(cfg.label_overrides[ntu_action]))
    return mapping


def skeleton_to_views(
    seq: NtuSkeletonSequence,
    sample: NtuSampleId,
    cfg: NtuConfig | None = None,
    *,
    views: Sequence[ViewSpec] | None = None,
) -> list[Clip]:
    """Render one parsed `.skeleton` sequence into N synthetic-viewpoint clips.

    Args:
        seq: Output of `read_skeleton_file`.
        sample: Parsed identifier, used for labels, ids and the per-sample seed.
        cfg: Conversion settings; defaults are CCTV-like.
        views: Explicit viewpoints, bypassing sampling. Useful for ablations and
            for tests that need a known geometry.

    Returns:
        One `Clip` per view. Empty if the take was rejected (no bodies, or a
        single body with `drop_single_person` set) -- the reason is logged.
    """
    cfg = cfg or NtuConfig()
    mapping = action_for(sample.action, cfg)

    keep = select_bodies(seq, max_bodies=cfg.max_people, min_valid_frames=cfg.min_valid_frames)
    if keep.size == 0:
        log.warning("%s: no usable bodies, skipping", sample.name)
        return []
    if cfg.drop_single_person and keep.size < 2:
        log.warning(
            "%s: mutual action A%03d but only %d body survived selection, skipping",
            sample.name, sample.action, keep.size,
        )
        return []

    world_25 = kinect_to_world(seq.xyz[:, keep])                    # (T, P, 25, 3)
    world_13 = ntu25_to_argus13(world_25)                            # (T, P, 13, 3)
    state_13 = ntu25_to_argus13(seq.tracking_state[:, keep])         # (T, P, 13)

    conf = np.zeros(state_13.shape, np.float32)
    for st, c in TRACKING_STATE_TO_CONF.items():
        conf[state_13 == st] = c
    # A body absent from a frame has NaN coordinates but a default state of 0,
    # which already gives conf 0; this makes the reverse direction explicit.
    conf[~np.isfinite(world_13).all(axis=-1)] = 0.0

    if views is None:
        views = sample_views(
            cfg.n_views,
            elevation_range=cfg.elevation_range,
            azimuth_range=cfg.azimuth_range,
            roll_range=cfg.roll_range,
            focal_range=cfg.focal_range,
            rng=cfg.rng_for(sample),
        )

    t = (np.arange(seq.n_frames, dtype=np.float32) / cfg.fps).astype(np.float32)

    # Padded slots get track id -1 so provenance stays aligned with the person axis.
    track_ids = np.full(cfg.max_people, -1, np.int64)
    track_ids[: keep.size] = seq.body_ids[keep][: cfg.max_people]

    clips: list[Clip] = []

    for k, view in enumerate(views):
        proj = reproject(
            world_13,
            view.elevation_deg,
            view.azimuth_deg,
            view.focal,
            image_size=(cfg.width, cfg.height),
            roll_deg=view.roll_deg,
        )
        uv = proj.uv
        scale, offset = 1.0, np.zeros(2, np.float32)
        if cfg.fit_to_frame:
            uv, scale, offset = fit_projection_to_frame(uv, (cfg.width, cfg.height))

        xy, c = harmonize(uv, conf)
        xy, c = pad_people(xy, c, cfg.max_people)

        clips.append(
            Clip(
                xy=xy,
                conf=c,
                t=t,
                label=mapping.label,
                action=mapping.action,
                source=SOURCE,
                fps=cfg.fps,
                width=cfg.width,
                height=cfg.height,
                clip_id=f"{sample.name}_v{k:02d}",
                group_id=sample.group_id,
                track_ids=track_ids,
                n_people=int(min(keep.size, cfg.max_people)),
                meta={
                    "ntu_action": sample.action,
                    "ntu_action_name": NTU_ACTION_LABELS[sample.action],
                    "ntu_ambiguous_label": sample.action in AMBIGUOUS_NTU_ACTIONS,
                    "setup": sample.setup,
                    "camera": sample.camera,
                    "subject": sample.subject,
                    "replication": sample.replication,
                    "view_index": k,
                    "view": view.as_dict(),
                    "fit_scale": float(scale),
                    "fit_offset": [float(offset[0]), float(offset[1])],
                    "synthetic_view": True,
                },
            )
        )
    return clips


def convert_skeleton_file(
    path: str | Path, cfg: NtuConfig | None = None, *, views: Sequence[ViewSpec] | None = None
) -> list[Clip]:
    """Parse and convert a single `.skeleton` file.

    Args:
        path: The `.skeleton` file; its stem must be a valid NTU sample id.
        cfg: Conversion settings.
        views: Explicit viewpoints; see `skeleton_to_views`.

    Returns:
        One `Clip` per synthetic view, possibly empty.

    Raises:
        ValueError: If the filename is not an NTU sample id or the file is
            malformed.
        KeyError: If the action class is not a mutual action.
    """
    cfg = cfg or NtuConfig()
    sample = parse_ntu_filename(path)
    seq = read_skeleton_file(path)
    return skeleton_to_views(seq, sample, cfg, views=views)


def iter_skeleton_files(
    root: str | Path, cfg: NtuConfig | None = None, *, exclude: Iterable[str] = ()
) -> Iterator[tuple[Path, NtuSampleId]]:
    """Yield `.skeleton` files under `root` that we actually want.

    Args:
        root: Directory holding `nturgb+d_skeletons` (searched recursively).
        cfg: Supplies `include_actions`.
        exclude: Sample ids to skip -- feed it `load_missing_skeleton_list`.

    Yields:
        ``(path, sample_id)`` in sorted order, so a run is reproducible.
    """
    cfg = cfg or NtuConfig()
    skip = set(exclude)
    for path in sorted(Path(root).rglob("*.skeleton")):
        try:
            sample = parse_ntu_filename(path)
        except ValueError:
            log.warning("skipping %s: not an NTU sample id", path.name)
            continue
        if sample.name in skip:
            continue
        if sample.action not in cfg.include_actions:
            continue
        yield path, sample


@dataclass(slots=True)
class ConvertSummary:
    """Counters from a directory conversion."""

    files_seen: int = 0
    files_converted: int = 0
    files_failed: int = 0
    clips_written: int = 0
    by_action: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "files_seen": self.files_seen,
            "files_converted": self.files_converted,
            "files_failed": self.files_failed,
            "clips_written": self.clips_written,
            "by_action": dict(sorted(self.by_action.items())),
            "failures": self.failures[:20],
        }


def convert_directory(
    src: str | Path,
    dst: str | Path,
    cfg: NtuConfig | None = None,
    *,
    missing_list: str | Path | None = None,
    overwrite: bool = False,
) -> ConvertSummary:
    """Convert every mutual-action `.skeleton` under `src` into npz clips in `dst`.

    Args:
        src: Directory of `.skeleton` files.
        dst: Output directory; created if needed.
        cfg: Conversion settings.
        missing_list: Path to NTU's `*_samples_with_missing_skeletons.txt`.
            Strongly recommended -- 535 of the NTU-120 samples have unusable
            skeletons and NTU ships the list precisely so you can drop them.
        overwrite: Re-render clips whose npz already exists.

    Returns:
        A `ConvertSummary`. Per-file failures are recorded, not raised: one
        corrupt file out of 114k should not kill an eight-hour run.
    """
    cfg = cfg or NtuConfig()
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    exclude = load_missing_skeleton_list(missing_list) if missing_list else set()

    summary = ConvertSummary()
    for path, sample in iter_skeleton_files(src, cfg, exclude=exclude):
        summary.files_seen += 1
        try:
            clips = convert_skeleton_file(path, cfg)
        except (ValueError, KeyError, OSError) as exc:
            summary.files_failed += 1
            summary.failures.append((sample.name, f"{type(exc).__name__}: {exc}"))
            log.exception("failed to convert %s", path)
            continue

        if not clips:
            summary.files_failed += 1
            summary.failures.append((sample.name, "no usable bodies"))
            continue

        for clip in clips:
            out = dst / f"{clip.clip_id}.npz"
            if out.exists() and not overwrite:
                continue
            clip.save(out)
            summary.clips_written += 1
            summary.by_action[clip.action] = summary.by_action.get(clip.action, 0) + 1
        summary.files_converted += 1

    return summary


__all__ = [
    "AMBIGUOUS_NTU_ACTIONS",
    "ActionMapping",
    "ConvertSummary",
    "JOINT_MAPPING_NOTES",
    "NTU25_JOINT_NAMES",
    "NTU25_TO_ARGUS13",
    "NTU_ACTION_LABELS",
    "NTU_FPS",
    "NTU_MUTUAL_ACTIONS",
    "NTU_TO_ARGUS",
    "NUM_NTU_JOINTS",
    "NtuConfig",
    "NtuSampleId",
    "NtuSkeletonSequence",
    "SOURCE",
    "TRACKING_STATE_TO_CONF",
    "action_for",
    "convert_directory",
    "convert_skeleton_file",
    "iter_skeleton_files",
    "kinect_to_world",
    "load_missing_skeleton_list",
    "ntu25_to_argus13",
    "parse_ntu_filename",
    "read_skeleton_file",
    "reproject",
    "sample_views",
    "select_bodies",
    "skeleton_to_views",
]
