"""Synthetic fixtures in each source dataset's *native* input format.

None of the real corpora can be redistributed (see `ACQUISITION.md`), and two of
the three cannot even be downloaded without a signed agreement. So the
converters are tested against data generated here: real `.skeleton` text files
in NTU's exact token layout, and real encoded video files, produced from one
shared 3D two-person rig.

Testing against a fixture in the native format is the point. A fake that skipped
the file format would leave the parser -- the component most likely to be
subtly wrong about a dataset nobody on the team has opened -- completely
untested.

The rig is a crude articulated figure, not a motion-capture replica. It is
adequate for what the tests assert: that joint counts, orderings, coordinate
frames, timestamps, presence masks and track policy come out right.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from argus.data.ntu import NTU25_JOINT_NAMES, NUM_NTU_JOINTS, kinect_to_world
from argus.data.video import Detection

# --------------------------------------------------------------------------
# Rig
# --------------------------------------------------------------------------
#: Body-local rest offsets in metres as (forward, left, up), keyed by NTU joint
#: name. `left` is the subject's anatomical left, matching both NTU and COCO.
_REST: Final[dict[str, tuple[float, float, float]]] = {
    "spine_base":     (0.00,  0.00,  0.00),
    "spine_mid":      (0.00,  0.00,  0.22),
    "spine_shoulder": (0.00,  0.00,  0.45),
    "neck":           (0.00,  0.00,  0.52),
    "head":           (0.00,  0.00,  0.66),
    "l_shoulder":     (0.00,  0.18,  0.44),
    "r_shoulder":     (0.00, -0.18,  0.44),
    "l_elbow":        (0.00,  0.20,  0.18),
    "r_elbow":        (0.00, -0.20,  0.18),
    "l_wrist":        (0.00,  0.21, -0.06),
    "r_wrist":        (0.00, -0.21, -0.06),
    "l_hand":         (0.00,  0.21, -0.14),
    "r_hand":         (0.00, -0.21, -0.14),
    "l_hand_tip":     (0.00,  0.21, -0.20),
    "r_hand_tip":     (0.00, -0.21, -0.20),
    "l_thumb":        (0.02,  0.17, -0.16),
    "r_thumb":        (0.02, -0.17, -0.16),
    "l_hip":          (0.00,  0.10, -0.02),
    "r_hip":          (0.00, -0.10, -0.02),
    "l_knee":         (0.00,  0.11, -0.45),
    "r_knee":         (0.00, -0.11, -0.45),
    "l_ankle":        (0.00,  0.11, -0.86),
    "r_ankle":        (0.00, -0.11, -0.86),
    "l_foot":         (0.12,  0.11, -0.92),
    "r_foot":         (0.12, -0.11, -0.92),
}

#: Joints driven by the reaching animation, per arm.
_ARM_JOINTS: Final[dict[str, tuple[str, ...]]] = {
    "left": ("l_elbow", "l_wrist", "l_hand", "l_hand_tip", "l_thumb"),
    "right": ("r_elbow", "r_wrist", "r_hand", "r_hand_tip", "r_thumb"),
}

#: Per-action reach profile: (arm, peak reach in metres, leg swing in metres).
#: A "kick" swings a leg instead of extending an arm.
_ACTION_MOTION: Final[dict[str, tuple[str, float, float]]] = {
    "punch": ("right", 0.55, 0.0),
    "push": ("both", 0.40, 0.0),
    "kick": ("right", 0.05, 0.55),
    "handshake": ("right", 0.30, 0.0),
    "high_five": ("right", 0.35, 0.0),
    "hug": ("both", 0.30, 0.0),
    "idle": ("right", 0.02, 0.0),
}

_NAME_TO_INDEX: Final[dict[str, int]] = {n: i for i, n in enumerate(NTU25_JOINT_NAMES)}


@dataclass(slots=True)
class PersonSpec:
    """One synthetic performer.

    Attributes:
        position: (x, z) ground position in the world frame, metres.
        facing_deg: Heading in degrees; 0 faces world -Z (away from the default
            camera), 90 faces world -X.
        height_scale: Multiplier on the rest skeleton, for size variety.
        action: Key of `_ACTION_MOTION` driving this person's limbs.
        phase: Offset into the motion bump, so two people are not synchronous.
        present: Optional (T,) bool mask. False frames are fully absent, which
            is how we test people entering and leaving mid-clip.
    """

    position: tuple[float, float] = (0.0, 0.0)
    facing_deg: float = 0.0
    height_scale: float = 1.0
    action: str = "idle"
    phase: float = 0.0
    present: np.ndarray | None = None


@dataclass(slots=True)
class SynthSpec:
    """Parameters for one synthetic take.

    Attributes:
        n_frames: Clip length.
        fps: Frame rate used for both the video container and NTU-style timing.
        people: The performers.
        noise_m: Per-joint Gaussian jitter in metres, standing in for sensor noise.
        occlusion_rate: Fraction of (frame, joint) pairs marked NotTracked.
        seed: Everything random here is drawn from this.
    """

    n_frames: int = 48
    fps: float = 30.0
    people: tuple[PersonSpec, ...] = ()
    noise_m: float = 0.004
    occlusion_rate: float = 0.0
    seed: int = 0


def _body_axes(facing_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (forward, left, up) unit vectors in the world frame.

    `left = up x forward` is what keeps chirality right-handed: for a subject
    facing away from the camera (world -Z), it puts their left hand on the
    image's left, which is what a real camera sees.
    """
    a = math.radians(facing_deg)
    forward = np.array([-math.sin(a), 0.0, -math.cos(a)])
    up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, forward)
    return forward, left, up


def _bump(u: np.ndarray) -> np.ndarray:
    """Smooth 0 -> 1 -> 0 profile over u in [0, 1]. A strike, roughly."""
    return np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 2


def synth_skeletons_3d(spec: SynthSpec) -> np.ndarray:
    """Generate a (T, P, 25, 3) world-frame skeleton animation.

    Args:
        spec: The take description.

    Returns:
        (T, P, 25, 3) float32 world coordinates in metres, NaN in frames where
        a person's `present` mask is False. Joint order is NTU's.
    """
    rng = np.random.default_rng(spec.seed)
    t_frames, n_people = spec.n_frames, len(spec.people)
    out = np.full((t_frames, n_people, NUM_NTU_JOINTS, 3), np.nan, np.float32)

    for p, person in enumerate(spec.people):
        forward, left, up = _body_axes(person.facing_deg)
        base = np.array([person.position[0], 0.0, person.position[1]])
        arm, reach, leg_swing = _ACTION_MOTION.get(person.action, _ACTION_MOTION["idle"])

        u = (np.arange(t_frames) / max(t_frames - 1, 1) + person.phase) % 1.0
        amp = _bump(u)

        for j, name in enumerate(NTU25_JOINT_NAMES):
            f, l, up_off = _REST[name]
            local = (
                forward * f
                + left * l
                + up * (up_off * person.height_scale)
            )
            pos = base + local                       # (3,)
            pos = np.repeat(pos[None, :], t_frames, axis=0)

            arms = (
                _ARM_JOINTS["left"] + _ARM_JOINTS["right"]
                if arm == "both"
                else _ARM_JOINTS[arm]
            )
            if name in arms:
                # Extend along the body's forward axis, more at the far end of
                # the chain so the arm straightens rather than translating.
                weight = 1.0 if "elbow" in name else 1.8
                pos = pos + np.outer(amp * reach * weight, forward)
                pos[:, 1] += amp * 0.10 * reach
            if leg_swing and name in ("r_knee", "r_ankle", "r_foot"):
                weight = 0.6 if "knee" in name else 1.0
                pos = pos + np.outer(amp * leg_swing * weight, forward)
                pos[:, 1] += amp * leg_swing * weight * 0.9

            # A little whole-body sway, so nothing is exactly static.
            sway = 0.02 * np.sin(2 * np.pi * (u + 0.25))
            pos = pos + np.outer(sway, left)
            out[:, p, j] = pos

        if spec.noise_m > 0:
            out[:, p] += rng.normal(0.0, spec.noise_m, out[:, p].shape).astype(np.float32)

        if person.present is not None:
            mask = np.asarray(person.present, bool)
            if mask.shape != (t_frames,):
                raise ValueError(f"present mask must be ({t_frames},), got {mask.shape}")
            out[~mask, p] = np.nan

    return out


def synth_tracking_state(spec: SynthSpec, xyz_world: np.ndarray) -> np.ndarray:
    """Generate Kinect-style per-joint tracking states for a synthetic take.

    Args:
        spec: Supplies `occlusion_rate` and `seed`.
        xyz_world: (T, P, 25, 3); NaN entries become state 0.

    Returns:
        (T, P, 25) int8 with values in {0, 1, 2}.
    """
    rng = np.random.default_rng(spec.seed + 1)
    shape = xyz_world.shape[:3]
    state = np.full(shape, 2, np.int8)
    if spec.occlusion_rate > 0:
        occluded = rng.random(shape) < spec.occlusion_rate
        state[occluded] = 1                          # Inferred
        very = rng.random(shape) < spec.occlusion_rate * 0.4
        state[very] = 0                              # NotTracked
    state[~np.isfinite(xyz_world).all(axis=-1)] = 0
    return state


def write_ntu_skeleton_file(
    path: str | Path,
    xyz_kinect: np.ndarray,
    *,
    tracking_state: np.ndarray | None = None,
    body_ids: Sequence[int] | None = None,
    color_size: tuple[int, int] = (1920, 1080),
    depth_size: tuple[int, int] = (512, 424),
) -> Path:
    """Write a `.skeleton` file in NTU's exact token layout.

    Mirrors the official `read_skeleton_file.m` field for field, including the
    six body-header integers, lean, per-body tracking state, the `jointCount`
    line, and the eleven float fields plus tracking state per joint. Frames
    where a body is entirely NaN are omitted from that frame's `bodyCount`,
    exactly as the Kinect SDK would have done.

    Args:
        path: Destination; the caller is responsible for the NTU-style stem.
        xyz_kinect: (T, B, 25, 3) Kinect camera-space metres. NaN = absent.
        tracking_state: (T, B, 25) int in {0, 1, 2}. Defaults to all-Tracked.
        body_ids: One tracking id per body. Defaults to Kinect-like large ints.
        color_size: Used to fabricate plausible colorX/colorY.
        depth_size: Used to fabricate plausible depthX/depthY.

    Returns:
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz_kinect, np.float64)
    if xyz.ndim != 4 or xyz.shape[2:] != (NUM_NTU_JOINTS, 3):
        raise ValueError(f"xyz_kinect must be (T, B, {NUM_NTU_JOINTS}, 3), got {xyz.shape}")
    n_frames, n_bodies = xyz.shape[0], xyz.shape[1]

    if tracking_state is None:
        tracking_state = np.where(
            np.isfinite(xyz).all(axis=-1), 2, 0
        ).astype(np.int8)
    tracking_state = np.asarray(tracking_state, np.int64)

    if body_ids is None:
        body_ids = [72057594037927936 + 1000 * b for b in range(n_bodies)]
    if len(body_ids) != n_bodies:
        raise ValueError(f"{len(body_ids)} body_ids for {n_bodies} bodies")

    present = np.isfinite(xyz).all(axis=-1).any(axis=-1)      # (T, B)
    lines: list[str] = [str(n_frames)]

    for f in range(n_frames):
        active = [b for b in range(n_bodies) if present[f, b]]
        lines.append(str(len(active)))
        for b in active:
            lines.append(
                f"{body_ids[b]} 0 1 0 1 0 0 "          # id, clipedEdges, hand*, isRestricted
                f"{0.01 * b:.6f} {0.02 * b:.6f} 2"     # leanX, leanY, trackingState
            )
            lines.append(str(NUM_NTU_JOINTS))
            for j in range(NUM_NTU_JOINTS):
                x, y, z = xyz[f, b, j]
                st = int(tracking_state[f, b, j])
                if not np.isfinite([x, y, z]).all():
                    x = y = z = 0.0
                    st = 0
                # NTU's own 2D projections. We never consume them, but a
                # fixture that omitted them would not exercise the field offsets.
                zc = z if abs(z) > 1e-6 else 1.0
                depth_x = depth_size[0] / 2 + 365.0 * x / zc
                depth_y = depth_size[1] / 2 - 365.0 * y / zc
                color_x = color_size[0] / 2 + 1050.0 * x / zc
                color_y = color_size[1] / 2 - 1050.0 * y / zc
                lines.append(
                    f"{x:.8f} {y:.8f} {z:.8f} "
                    f"{depth_x:.6f} {depth_y:.6f} {color_x:.6f} {color_y:.6f} "
                    f"1.000000 0.000000 0.000000 0.000000 {st}"
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_ntu_sample(
    directory: str | Path,
    *,
    action: int,
    setup: int = 1,
    camera: int = 2,
    subject: int = 3,
    replication: int = 1,
    spec: SynthSpec | None = None,
) -> Path:
    """Write one correctly named synthetic `.skeleton` file.

    Args:
        directory: Output directory.
        action: NTU class id, e.g. 50 for punching.
        setup: NTU setup number.
        camera: NTU camera id.
        subject: NTU performer id.
        replication: NTU replication number.
        spec: Take description; defaults to a two-person interaction whose
            motion matches the action where one is defined.

    Returns:
        The path written.
    """
    from argus.data.ntu import NTU_TO_ARGUS

    if spec is None:
        name = NTU_TO_ARGUS[action].action if action in NTU_TO_ARGUS else "idle"
        motion = name if name in _ACTION_MOTION else "idle"
        spec = SynthSpec(
            n_frames=40,
            people=(
                PersonSpec(position=(-0.45, 0.0), facing_deg=90.0, action=motion),
                PersonSpec(position=(0.45, 0.0), facing_deg=-90.0, action="idle", phase=0.15),
            ),
            seed=action,
        )

    world = synth_skeletons_3d(spec)
    state = synth_tracking_state(spec, world)
    # `kinect_to_world` is its own inverse (two sign flips), so the same call
    # takes us back into the frame the file format is defined in.
    kinect = kinect_to_world(world)
    kinect = kinect + np.array([0.0, 0.0, 3.2], np.float32)   # push in front of the sensor

    stem = f"S{setup:03d}C{camera:03d}P{subject:03d}R{replication:03d}A{action:03d}"
    return write_ntu_skeleton_file(
        Path(directory) / f"{stem}.skeleton", kinect, tracking_state=state
    )


# --------------------------------------------------------------------------
# Video fixtures
# --------------------------------------------------------------------------
#: COCO-17 order, and where each one comes from in the NTU rig. Eyes and ears
#: have no rig counterpart and are synthesised around the head; Argus drops them
#: anyway, but a 17-wide array is what the converter must be fed.
COCO17_NAMES: Final[tuple[str, ...]] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
)

#: COCO index -> NTU joint name, or None for the face points.
_COCO_FROM_NTU: Final[tuple[str | None, ...]] = (
    "head", None, None, None, None,
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
)


def synth_coco17_3d(xyz_world: np.ndarray, spec: SynthSpec) -> np.ndarray:
    """Build a (T, P, 17, 3) COCO-topology skeleton from the 25-joint rig.

    Args:
        xyz_world: (T, P, 25, 3) from `synth_skeletons_3d`.
        spec: Supplies the per-person facing used to place eyes and ears.

    Returns:
        (T, P, 17, 3) float32 world coordinates.
    """
    t_frames, n_people = xyz_world.shape[0], xyz_world.shape[1]
    out = np.full((t_frames, n_people, 17, 3), np.nan, np.float32)

    for c, src in enumerate(_COCO_FROM_NTU):
        if src is not None:
            out[:, :, c] = xyz_world[:, :, _NAME_TO_INDEX[src]]

    head = xyz_world[:, :, _NAME_TO_INDEX["head"]]
    for p in range(n_people):
        forward, left, up = _body_axes(spec.people[p].facing_deg)
        f, l, u = forward.astype(np.float32), left.astype(np.float32), up.astype(np.float32)
        out[:, p, 0] = head[:, p] + f * 0.10                      # nose
        out[:, p, 1] = head[:, p] + f * 0.08 + l * 0.035 + u * 0.03
        out[:, p, 2] = head[:, p] + f * 0.08 - l * 0.035 + u * 0.03
        out[:, p, 3] = head[:, p] + l * 0.08 + u * 0.01           # ears
        out[:, p, 4] = head[:, p] - l * 0.08 + u * 0.01
    return out


@dataclass(slots=True)
class SynthVideo:
    """A rendered fixture video and the ground truth used to draw it.

    Attributes:
        path: The encoded file.
        xy: (T, P, 17, 2) float32 pixel coordinates, NaN where absent.
        conf: (T, P, 17) float32 confidences, 0 where absent.
        track_ids: (P,) int64 identities.
        width: Frame width.
        height: Frame height.
        fps: Frame rate written into the container.
    """

    path: Path
    xy: np.ndarray
    conf: np.ndarray
    track_ids: np.ndarray
    width: int
    height: int
    fps: float


#: Stick-figure bones over COCO-17 indices, for rendering only.
_COCO_EDGES: Final[tuple[tuple[int, int], ...]] = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
)


def make_synth_video(
    path: str | Path,
    spec: SynthSpec | None = None,
    *,
    width: int = 640,
    height: int = 360,
    elevation_deg: float = 25.0,
    azimuth_deg: float = 10.0,
    focal: float = 700.0,
    fourcc: str = "mp4v",
) -> SynthVideo:
    """Render a synthetic take to a real encoded video plus its ground truth.

    The returned `xy` / `conf` are what a perfect pose tracker would output, and
    are what `ReplayPoseTracker` feeds to the converter -- so the video
    converter is exercised end to end on a genuine decoded file while the
    assertions stay independent of detector quality.

    Args:
        path: Output video file.
        spec: Take description; defaults to a two-person punch.
        width: Frame width.
        height: Frame height.
        elevation_deg: Synthetic camera elevation, CCTV-like by default.
        azimuth_deg: Synthetic camera azimuth.
        focal: Focal length in pixels.
        fourcc: OpenCV codec tag. "mp4v" is the one that is reliably present in
            the opencv wheels on macOS.

    Returns:
        A `SynthVideo`.

    Raises:
        OSError: If OpenCV cannot open a writer for `path`.
    """
    from argus.data.reproject import fit_projection_to_frame, reproject

    spec = spec or default_pair_spec("punch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    world25 = synth_skeletons_3d(spec)
    world17 = synth_coco17_3d(world25, spec)
    uv = reproject(
        world17, elevation_deg, azimuth_deg, focal, image_size=(width, height)
    ).uv
    uv, _, _ = fit_projection_to_frame(uv, (width, height), margin=0.12)

    conf = np.where(np.isfinite(uv).all(axis=-1), 0.9, 0.0).astype(np.float32)
    uv = np.where(conf[..., None] > 0, uv, np.nan).astype(np.float32)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), spec.fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"OpenCV could not open a video writer for {path} (fourcc={fourcc})")
    try:
        palette = [(60, 220, 60), (60, 120, 240), (220, 200, 60)]
        for f in range(spec.n_frames):
            frame = np.full((height, width, 3), 24, np.uint8)
            for p in range(uv.shape[1]):
                colour = palette[p % len(palette)]
                pts = uv[f, p]
                for a, b in _COCO_EDGES:
                    if np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all():
                        cv2.line(
                            frame,
                            (int(pts[a][0]), int(pts[a][1])),
                            (int(pts[b][0]), int(pts[b][1])),
                            colour, 3, cv2.LINE_AA,
                        )
                for k in range(17):
                    if np.isfinite(pts[k]).all():
                        cv2.circle(frame, (int(pts[k][0]), int(pts[k][1])), 4, colour, -1)
            writer.write(frame)
    finally:
        writer.release()

    return SynthVideo(
        path=path,
        xy=uv,
        conf=conf,
        track_ids=np.arange(1, uv.shape[1] + 1, dtype=np.int64),
        width=width,
        height=height,
        fps=spec.fps,
    )


def default_pair_spec(action: str = "punch", *, n_frames: int = 40, seed: int = 7) -> SynthSpec:
    """A two-person, face-to-face take with one performer doing `action`.

    Args:
        action: Key of `_ACTION_MOTION`.
        n_frames: Clip length.
        seed: Noise seed.

    Returns:
        A `SynthSpec`.
    """
    return SynthSpec(
        n_frames=n_frames,
        people=(
            PersonSpec(position=(-0.45, 0.0), facing_deg=90.0, action=action),
            PersonSpec(position=(0.45, 0.0), facing_deg=-90.0, action="idle", phase=0.2),
        ),
        seed=seed,
    )


@dataclass(slots=True)
class ReplayPoseTracker:
    """A `PoseTracker` that replays a known ground truth.

    Lets the tests drive the converter's *track policy* -- slot assignment,
    entering and leaving, short-track pruning, id switches -- with the exact
    tracker behaviour each case needs, instead of hoping a detector happens to
    produce it on a rendered stick figure.

    The cursor advances once per *call*, i.e. once per kept frame. With
    `VideoConfig.stride` > 1 the replayed poses therefore no longer line up with
    the frames actually decoded; that is fine for exercising the policy, but do
    not assert pixel agreement with the video in that case.

    Attributes:
        xy: (T, P, 17, 2) ground-truth pixels; NaN frames are reported as absent.
        conf: (T, P, 17) confidences; a person with all-zero conf in a frame is
            not emitted at all, mimicking a lost track.
        track_ids: (P,) base identity per person.
        id_switch: Optional ``{person_index: (frame, new_id)}``. From `frame`
            onwards that person is reported under `new_id`, which is exactly
            what ByteTrack does after a long occlusion.
        drop_frames: Frame indices where the tracker returns nothing at all.
    """

    xy: np.ndarray
    conf: np.ndarray
    track_ids: np.ndarray
    id_switch: dict[int, tuple[int, int]] = field(default_factory=dict)
    drop_frames: frozenset[int] = frozenset()
    _cursor: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        self._cursor = 0

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        i = self._cursor
        self._cursor += 1
        if i >= self.xy.shape[0] or i in self.drop_frames:
            return []

        out: list[Detection] = []
        for p in range(self.xy.shape[1]):
            conf = self.conf[i, p]
            if not (conf > 0).any():
                continue
            tid = int(self.track_ids[p])
            switch = self.id_switch.get(p)
            if switch is not None and i >= switch[0]:
                tid = int(switch[1])
            out.append(Detection(tid, self.xy[i, p].astype(np.float32), conf.astype(np.float32)))
        return out


def make_video_dataset(
    root: str | Path,
    *,
    n_per_class: int = 2,
    layout: tuple[str, str] = ("Fight", "NonFight"),
    n_frames: int = 24,
    width: int = 320,
    height: int = 180,
) -> dict[str, list[SynthVideo]]:
    """Build a small RWF-2000-shaped directory tree of synthetic videos.

    RWF-2000 ships as ``train/Fight/*.avi`` and ``train/NonFight/*.avi``, and
    RLVS as ``Violence`` / ``NonViolence``; both are handled by
    `argus.data.video.label_from_directory`, and this exercises that path.

    Args:
        root: Directory to create the tree under.
        n_per_class: Videos per class.
        layout: Directory names for (violent, non-violent).
        n_frames: Frames per video.
        width: Frame width.
        height: Frame height.

    Returns:
        ``{directory_name: [SynthVideo, ...]}``.
    """
    root = Path(root)
    out: dict[str, list[SynthVideo]] = {}
    actions = {layout[0]: "punch", layout[1]: "handshake"}
    for folder, action in actions.items():
        vids = []
        for i in range(n_per_class):
            spec = default_pair_spec(action, n_frames=n_frames, seed=hash((folder, i)) % 10_000)
            vids.append(
                make_synth_video(
                    root / folder / f"{folder.lower()}_{i:03d}.mp4",
                    spec,
                    width=width,
                    height=height,
                )
            )
        out[folder] = vids
    return out


__all__ = [
    "COCO17_NAMES",
    "PersonSpec",
    "ReplayPoseTracker",
    "SynthSpec",
    "SynthVideo",
    "default_pair_spec",
    "make_ntu_sample",
    "make_synth_video",
    "make_video_dataset",
    "synth_coco17_3d",
    "synth_skeletons_3d",
    "synth_tracking_state",
    "write_ntu_skeleton_file",
]
