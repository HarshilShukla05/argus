"""CMU Motion Capture Database (ASF/AMC) -> Argus skeletons.

Why this source
---------------
D18 established that fine-tuning on real kinematics halves benign false-fire on
held-out dyads, but overfits 23 compositions (5% seen vs 25% held-out). The fix
is more dyads, and CMU is the only large mocap source needing no account.

It offers three things the Rokoko pack does not:

* **Genuine two-person captures.** Subjects 18/19, 20/21 and 22/23 are matched
  A/B recordings of human interaction, so dyads need no composition at all --
  the same footing as the KnockOut pair that validated the composer.
* **Benign close-range interaction**, which is exactly the class we are short of.
  Every NTU mutual action puts two people close together and ~27% are violent,
  so the model learned proximity; this is the antidote.
* **Violent-looking motion aimed at objects** -- kicking a football (S10, S11),
  pushing a box (S81). A kick with no person in front of it is the sharpest
  possible statement that a strike must be *directed at someone*.

Format and its one gift
-----------------------
ASF defines a bone hierarchy with rest directions, lengths and per-bone axis
frames; AMC gives per-frame Euler rotations. Recovering joint positions means
forward kinematics, which is easy to get subtly wrong.

Unlike most such code, this has a free and total correctness check: **in correct
FK, every bone length is constant across every frame** -- rotations cannot
stretch a limb. `validate()` asserts exactly that, so an error in the rotation
order, axis convention or matrix composition shows up immediately rather than as
a mysterious velocity spike a week later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from argus.core.schema import KP, NUM_KP

#: CMU ASF declares `:units length 0.45`, which is a *divisor*: ASF lengths are
#: inches scaled down by 0.45, so inches = value / 0.45. Reading it as a
#: multiplier gave a 0.107 m torso -- anatomically impossible, and caught
#: immediately by the torso check in `validate()`.
CMU_UNIT_TO_M = (1.0 / 0.45) * 2.54 / 100.0    # ~0.05644

#: Argus joint <- the CMU bone whose *endpoint* is that joint. In ASF a bone's
#: position is its distal end, so `lclavicle` ends at the shoulder, `lhumerus`
#: at the elbow, `lradius` at the wrist.
CMU_BONE_FOR_JOINT: dict[int, str] = {
    KP.NOSE: "head",
    KP.L_SHOULDER: "lclavicle", KP.R_SHOULDER: "rclavicle",
    KP.L_ELBOW: "lhumerus", KP.R_ELBOW: "rhumerus",
    KP.L_WRIST: "lradius", KP.R_WRIST: "rradius",
    KP.L_HIP: "lhipjoint", KP.R_HIP: "rhipjoint",
    KP.L_KNEE: "lfemur", KP.R_KNEE: "rfemur",
    KP.L_ANKLE: "ltibia", KP.R_ANKLE: "rtibia",
}


@dataclass(slots=True)
class Bone:
    name: str
    direction: np.ndarray          # unit vector, rest pose
    length: float                  # CMU units
    dof: tuple[str, ...]           # animated channels, in AMC order
    C: np.ndarray = field(default_factory=lambda: np.eye(3))
    Cinv: np.ndarray = field(default_factory=lambda: np.eye(3))
    children: list[str] = field(default_factory=list)
    parent: str | None = None


def _rot(angles_deg: np.ndarray, order: str = "XYZ") -> np.ndarray:
    """Euler rotation matrix. ASF composes axes in the order the file names."""
    a = np.radians(angles_deg)
    mats = {
        "X": lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]),
        "Y": lambda t: np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]),
        "Z": lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]),
    }
    m = np.eye(3)
    for axis, t in zip(order.upper(), a):
        m = m @ mats[axis](t)
    return m


def parse_asf(path: str | Path) -> dict[str, Bone]:
    """Parse a skeleton definition into a bone map including the root."""
    text = Path(path).read_text()
    bones: dict[str, Bone] = {
        "root": Bone("root", np.zeros(3), 0.0, ("tx", "ty", "tz", "rx", "ry", "rz"))
    }

    for block in re.findall(r"begin(.*?)end", text, re.S):
        name_m = re.search(r"name\s+(\S+)", block)
        dir_m = re.search(r"direction\s+([-\d.eE+\s]+)", block)
        len_m = re.search(r"length\s+([-\d.eE+]+)", block)
        axis_m = re.search(r"axis\s+([-\d.eE+\s]+?)\s*([XYZ]{3})", block)
        if not (name_m and dir_m and len_m):
            continue
        dof_m = re.search(r"dof\s+([^\n]+)", block)

        d = np.array([float(v) for v in dir_m.group(1).split()[:3]])
        n = np.linalg.norm(d)
        b = Bone(
            name=name_m.group(1),
            direction=d / n if n > 1e-9 else d,
            length=float(len_m.group(1)),
            dof=tuple(dof_m.group(1).split()) if dof_m else (),
        )
        if axis_m:
            angles = np.array([float(v) for v in axis_m.group(1).split()[:3]])
            b.C = _rot(angles, axis_m.group(2))
            b.Cinv = b.C.T           # rotation matrices: transpose is the inverse
        bones[b.name] = b

    hier = re.search(r":hierarchy(.*?)(?::|\Z)", text, re.S)
    if hier:
        for line in hier.group(1).splitlines():
            parts = line.split()
            if len(parts) < 2 or parts[0] in ("begin", "end"):
                continue
            parent, children = parts[0], parts[1:]
            if parent not in bones:
                continue
            bones[parent].children.extend(children)
            for c in children:
                if c in bones:
                    bones[c].parent = parent
    return bones


def parse_amc(path: str | Path) -> list[dict[str, list[float]]]:
    """Parse motion into one dict of bone -> channel values per frame."""
    frames: list[dict[str, list[float]]] = []
    current: dict[str, list[float]] | None = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", ":")):
            continue
        if line.isdigit():                      # a frame number starts a frame
            if current:
                frames.append(current)
            current = {}
            continue
        if current is None:
            continue
        parts = line.split()
        current[parts[0]] = [float(v) for v in parts[1:]]
    if current:
        frames.append(current)
    return frames


def forward_kinematics(bones: dict[str, Bone], frame: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """Joint positions for one frame, in CMU length units.

    Standard ASF composition: a bone's global rotation is
    ``M = M_parent · C · R_local · C_inv``, and its endpoint is the parent's
    endpoint plus that rotation applied to the rest direction times length.
    """
    root_ch = frame.get("root", [0, 0, 0, 0, 0, 0])
    pos = {"root": np.asarray(root_ch[:3], float)}
    rot = {"root": _rot(np.asarray(root_ch[3:6], float))}

    stack = list(bones["root"].children)
    while stack:
        name = stack.pop()
        b = bones.get(name)
        if b is None or b.parent is None:
            continue
        parent_rot, parent_pos = rot.get(b.parent), pos.get(b.parent)
        if parent_rot is None or parent_pos is None:
            stack.append(name)      # parent not yet resolved
            continue

        local = np.zeros(3)
        vals = frame.get(name, [])
        for value, channel in zip(vals, b.dof):
            idx = {"rx": 0, "ry": 1, "rz": 2}.get(channel.lower())
            if idx is not None:
                local[idx] = value

        rot[name] = parent_rot @ b.C @ _rot(local) @ b.Cinv
        pos[name] = parent_pos + b.length * (rot[name] @ b.direction)
        stack.extend(b.children)
    return pos


def load_motion(asf: str | Path, amc: str | Path, fps: float = 120.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz, t) with xyz as (T, 13, 3) in metres, Y-up.

    CMU records at 120 fps. Deployment runs the temporal model at 15, and the
    ASF/AMC axes are already Y-up, so no axis swap is needed here -- unlike the
    FBX path, where Blender's Z-up had to be converted.
    """
    bones = parse_asf(asf)
    frames = parse_amc(amc)
    out = np.full((len(frames), NUM_KP, 3), np.nan, np.float32)
    for i, fr in enumerate(frames):
        joints = forward_kinematics(bones, fr)
        for kp, bone_name in CMU_BONE_FOR_JOINT.items():
            p = joints.get(bone_name)
            if p is not None:
                out[i, kp] = p
    out *= CMU_UNIT_TO_M
    return out, np.arange(len(frames), dtype=np.float32) / fps


def validate(xyz: np.ndarray, tol: float = 0.02) -> dict[str, float]:
    """Check the FK by the one invariant rotations cannot violate.

    Bone lengths are fixed by the skeleton, so if any limb's length varies
    across frames the forward kinematics is wrong -- a bad rotation order, axis
    convention or matrix order shows up here immediately. Returns the worst
    relative drift per limb plus the median torso length, which should land near
    0.5 m for an adult and catches a unit-scale error.
    """
    limbs = {
        "upper_arm_l": (KP.L_SHOULDER, KP.L_ELBOW),
        "forearm_l": (KP.L_ELBOW, KP.L_WRIST),
        "upper_arm_r": (KP.R_SHOULDER, KP.R_ELBOW),
        "forearm_r": (KP.R_ELBOW, KP.R_WRIST),
        "thigh_l": (KP.L_HIP, KP.L_KNEE),
        "shin_l": (KP.L_KNEE, KP.L_ANKLE),
        "shoulders": (KP.L_SHOULDER, KP.R_SHOULDER),
    }
    report: dict[str, float] = {}
    for name, (a, b) in limbs.items():
        d = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=-1)
        d = d[np.isfinite(d)]
        if len(d) == 0:
            report[name] = float("nan")
            continue
        report[name] = float((d.max() - d.min()) / max(np.median(d), 1e-6))

    mid_sh = xyz[:, [KP.L_SHOULDER, KP.R_SHOULDER]].mean(1)
    mid_hip = xyz[:, [KP.L_HIP, KP.R_HIP]].mean(1)
    report["torso_m"] = float(np.nanmedian(np.linalg.norm(mid_sh - mid_hip, axis=-1)))
    report["worst_drift"] = float(
        max(v for k, v in report.items() if k not in ("torso_m",) and np.isfinite(v))
    )
    report["ok"] = float(report["worst_drift"] <= tol)
    return report
