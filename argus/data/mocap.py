"""FBX motion capture -> Argus skeletons.

Why this matters more than the clip count suggests
--------------------------------------------------
NTU taught us relational structure but cannot teach kinematics: it is lab-acted,
so subjects pull their punches and swing their arms theatrically through hugs.
Measured, a hug's wrist moves *faster* than a punch's there (D16). The single
strongest physical discriminator we have is not merely weak in that data, it is
inverted.

Motion capture fixes exactly that. It records a real strike at real speed, and
it knows precisely which frame the motion begins -- which also closes D9, where
operator reaction time made the latency target unmeasurable.

Requires `bpy` (Blender as a Python module) for FBX parsing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from argus.core.schema import KP, NUM_KP

#: Mixamo rig -> Argus 13. Each entry is the bone whose *head* is the joint.
#: Mixamo's Left/Right are anatomical, matching COCO, so no mirroring is needed.
MIXAMO_TO_ARGUS: dict[int, str] = {
    KP.NOSE: "Head",
    KP.L_SHOULDER: "LeftArm",
    KP.R_SHOULDER: "RightArm",
    KP.L_ELBOW: "LeftForeArm",
    KP.R_ELBOW: "RightForeArm",
    KP.L_WRIST: "LeftHand",
    KP.R_WRIST: "RightHand",
    KP.L_HIP: "LeftUpLeg",
    KP.R_HIP: "RightUpLeg",
    KP.L_KNEE: "LeftLeg",
    KP.R_KNEE: "RightLeg",
    KP.L_ANKLE: "LeftFoot",
    KP.R_ANKLE: "RightFoot",
}

#: Filename -> (action, label). Names come from the Rokoko/Mixamo packs.
#: Weapon actions are excluded by default: a knife or sword is not present in
#: the skeleton, so the model would be asked to separate "slash" from "reach"
#: using information the features do not contain.
ACTION_MAP: dict[str, tuple[str, int]] = {
    "boxing": ("punch", 1),
    "shadowboxing": ("shadow_punch", 0),   # real strike kinematics, no target
    "bigfrontkick": ("kick", 1),
    "roundhousekick": ("kick", 1),
    "knockout_winner": ("knock_over", 1),
    "knockout_loser": ("knock_over_victim", 1),
    "fightingidle": ("fight_stance", 0),
    "punching": ("punch", 1),
    "crosspunch": ("punch", 1),
    "hookpunch": ("punch", 1),
    "jab": ("punch", 1),
    "elbowpunch": ("punch", 1),
    "kicking": ("kick", 1),
    "headhit": ("struck_reaction", 1),
    "stomachhit": ("struck_reaction", 1),
    "knockedout": ("struck_reaction", 1),
    # Negatives -- fast arm motion that is not violence. These are the point:
    # our worst measured failure is high_five at 25%, and NTU has no clean
    # examples of harmless-but-quick limb movement.
    "waving": ("wave", 0),
    "clapping": ("clap", 0),
    "salute": ("salute", 0),
    "cheering": ("cheer", 0),
    "highfive": ("high_five", 0),
    "handshake": ("handshake", 0),
    "hiphopdancing": ("dance", 0),
    "dancing": ("dance", 0),
}


@dataclass(slots=True)
class MocapClip:
    """3D joint trajectories from one animation."""

    xyz: np.ndarray      # (T, 13, 3) world coords, Y-up, metres
    t: np.ndarray        # (T,) seconds
    name: str
    action: str
    label: int
    fps: float

    @property
    def torso_length(self) -> float:
        mid_sh = self.xyz[:, [KP.L_SHOULDER, KP.R_SHOULDER]].mean(1)
        mid_hip = self.xyz[:, [KP.L_HIP, KP.R_HIP]].mean(1)
        return float(np.median(np.linalg.norm(mid_sh - mid_hip, axis=-1)))


def classify(filename: str) -> tuple[str, int]:
    """Map a filename to (action, label), falling back to unknown/negative.

    Longest pattern wins. Substring matching in declaration order got this
    wrong: `boxing` matched `ShadowBoxing`, labelling a strike-at-nothing clip
    as real violence. Patterns are stripped the same way the key is, so keys
    containing underscores (`knockout_winner`) still match.
    """
    key = re.sub(r"[^a-z]", "", Path(filename).stem.lower().replace("_mixamo", ""))
    best: tuple[str, int] | None = None
    best_len = -1
    for pat, val in ACTION_MAP.items():
        clean = re.sub(r"[^a-z]", "", pat)
        if clean in key and len(clean) > best_len:
            best, best_len = val, len(clean)
    return best if best is not None else ("unknown", 0)


def _drop_rest_pose(
    xyz: np.ndarray, frames: list[int], outlier_ratio: float = 8.0
) -> tuple[np.ndarray, list[int]]:
    """Discard leading frames still holding the armature's rest pose.

    Blender's first evaluated frame after an FBX import returns the bind pose
    rather than the animation. Measured on the Rokoko pack: frame 0 sat at the
    world origin while the entire clip is three metres away, producing a
    6.4 torso-length step and an apparent 154 TL/s "punch" -- roughly 73 m/s,
    four times a world-record strike.

    Priming the depsgraph by setting another frame first does not reliably fix
    it, so the artefact is detected and removed instead. The test is on the data
    rather than on Blender's internals: a first step many times the median is
    not human motion. Deliberately conservative -- `outlier_ratio` is high
    enough that a genuinely explosive opening frame is kept.
    """
    if len(xyz) < 4:
        return xyz, frames
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).mean(axis=1)
    median = float(np.median(step[1:]))
    if median > 0 and step[0] > outlier_ratio * median:
        return xyz[1:], frames[1:]
    return xyz, frames


def load_fbx(path: str | Path, target_fps: float | None = None) -> MocapClip | None:
    """Extract Argus-13 joint trajectories from one FBX animation.

    Blender is Z-up right-handed; `reproject.py` expects Y-up (OpenGL style), so
    coordinates are converted on the way out. Mixamo exports in centimetres, so
    the result is rescaled to metres by checking torso length against human
    proportions rather than assuming a fixed factor -- packs differ.
    """
    import bpy

    path = Path(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.fbx(filepath=str(path.resolve()))
    except Exception:
        return None

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        return None
    arm = arms[0]

    bones = {}
    for kp, suffix in MIXAMO_TO_ARGUS.items():
        match = [b for b in arm.pose.bones if b.name.split(":")[-1] == suffix]
        if not match:
            return None
        bones[kp] = match[0]

    scene = bpy.context.scene
    src_fps = float(scene.render.fps)
    step = max(1, round(src_fps / target_fps)) if target_fps else 1
    frames = list(range(scene.frame_start, scene.frame_end + 1, step))

    xyz = np.zeros((len(frames), NUM_KP, 3), np.float32)
    for i, f in enumerate(frames):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        mat = arm.matrix_world
        for kp, bone in bones.items():
            p = mat @ bone.head
            # Blender Z-up -> Y-up right-handed.
            xyz[i, kp] = (p.x, p.z, -p.y)

    xyz, frames = _drop_rest_pose(xyz, frames)

    action, label = classify(path.name)
    clip = MocapClip(
        xyz=xyz,
        t=np.arange(len(frames), dtype=np.float32) * (step / src_fps),
        name=path.stem,
        action=action,
        label=label,
        fps=src_fps / step,
    )

    # Normalize units. An adult torso is ~0.5 m; anything near 50 is centimetres.
    tl = clip.torso_length
    if tl > 5.0:
        clip.xyz /= 100.0
    elif tl < 0.05:
        clip.xyz *= 100.0
    return clip


def strike_onset(clip: MocapClip, min_speed_frac: float = 0.25) -> int | None:
    """Frame at which the striking limb begins its committed movement.

    This is the payload of using mocap at all. Operator keypress marks trail a
    real strike by 200-300 ms -- the same magnitude as the entire latency target
    -- so onsets marked by hand cannot measure it. Here the trajectory is known
    exactly.

    The onset is taken as the last frame before the peak at which the fastest
    limb was still below `min_speed_frac` of its peak speed: the moment
    acceleration commits, not the moment of impact.
    """
    if clip.label == 0 or len(clip.t) < 4:
        return None
    dt = float(np.median(np.diff(clip.t)))
    limbs = [KP.L_WRIST, KP.R_WRIST, KP.L_ANKLE, KP.R_ANKLE]
    speed = np.linalg.norm(np.gradient(clip.xyz[:, limbs], dt, axis=0), axis=-1)  # (T, 4)
    fastest = speed.max(axis=1)
    if not np.isfinite(fastest).any() or fastest.max() <= 0:
        return None

    peak = int(np.argmax(fastest))
    thr = fastest[peak] * min_speed_frac
    i = peak
    while i > 0 and fastest[i - 1] >= thr:
        i -= 1
    return i


def load_directory(
    src: str | Path, target_fps: float | None = None
) -> list[MocapClip]:
    """Load every FBX under `src`, skipping any that fail to parse."""
    out = []
    for p in sorted(Path(src).rglob("*.fbx")):
        clip = load_fbx(p, target_fps)
        if clip is not None:
            out.append(clip)
    return out
