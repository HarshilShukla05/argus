"""Build dyad clips from CMU MoCap and render them as CCTV views.

    python scripts/build_cmu_dyads.py

Three kinds of dyad come out of this, and the second and third matter most:

1. **Native pairs** (S18/19, S20/21, S22/23) -- A and B were captured together,
   so trial N of each is already a dyad in a shared world frame. Verified: all
   48 pairs sit at 1.7-1.8 torso-lengths median separation, which is exactly the
   close-range interaction distance NTU has almost none of that is benign.

2. **Composed strikes** (S144 punching, S74 kicks) -- a real strike placed so it
   lands on a passive defender.

3. **Object-directed motion** (S10/S11 kicking a football, S81 pushing a box)
   composed with a bystander placed *beside* rather than in front. Fast limbs, a
   person present, and no one being struck. D18 left held-out benign false-fire
   at 25%, and this is the most direct counter-example available: the motion
   alone is not the crime, the target is.
"""

from __future__ import annotations

import argparse
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.core.schema import KP  # noqa: E402
from argus.data.cmu import load_motion, validate  # noqa: E402
from argus.core.schema import DYAD_MAX_DIST_TL  # noqa: E402
from argus.data.compose import (  # noqa: E402
    MIN_BENIGN_CLEARANCE_TL, Dyad, compose_benign_dyad, compose_strike_dyad,
    facing_vector, limb_clearance, mid_hip, native_dyad,
)
from argus.data.mocap import MocapClip  # noqa: E402
from argus.data.reproject import reproject, sample_views  # noqa: E402

#: Matched A/B captures. Benign interaction -- talking, gesturing, playing.
NATIVE_PAIRS = ((18, 19, "interaction"), (20, 21, "at_play"), (22, 23, "interaction"))

#: Single-person sources: subject -> (action, label)
SINGLES: dict[int, tuple[str, int]] = {
    144: ("punch", 1),
    74: ("kick", 1),
    135: ("martial_walk", 0),
    10: ("kick_object", 0),
    11: ("kick_object", 0),
    81: ("push_object", 0),
}

#: Passive clips to receive a composed strike. Martial-arts walks stand upright
#: and still, which is what a defender needs to be.
DEFENDER_SUBJECTS = (135,)

MAX_FRAMES = 900          # ~7.5 s at 120 fps; long clips add windows, not variety


def as_clip(subj: int, trial: int, action: str, label: int) -> MocapClip | None:
    """Load one CMU trial as a `MocapClip`, rejecting anything that fails FK."""
    asf = Path(f"data/mocap/cmu/{subj}.asf")
    amc = Path(f"data/mocap/cmu/{subj}_{trial:02d}.amc")
    if not (asf.exists() and amc.exists()):
        return None
    try:
        xyz, t = load_motion(asf, amc)
    except Exception:
        return None
    if len(t) < 40:
        return None
    xyz, t = xyz[:MAX_FRAMES], t[:MAX_FRAMES]

    # The FK invariant is cheap and total; a clip that fails it is corrupt and
    # would inject impossible velocities into training.
    r = validate(xyz)
    if not r["ok"] or not (0.35 < r["torso_m"] < 0.70):
        return None

    return MocapClip(
        xyz=xyz, t=t, name=f"cmu{subj}_{trial:02d}",
        action=action, label=label, fps=120.0,
    )


def trials_for(subj: int) -> list[int]:
    return sorted(
        int(m.group(1))
        for f in Path("data/mocap/cmu").glob(f"{subj}_*.amc")
        if (m := re.search(r"_(\d+)\.amc$", f.name))
    )


def place_beside(dyad_a: MocapClip, dyad_b: MocapClip) -> Dyad | None:
    """Put B beside A, far enough that no limb ever reaches them.

    For object-directed motion this is the entire point: A kicks a football or
    shoves a box while B stands nearby and *is not struck*. A model that fires on
    this has learned "fast limb" rather than "fast limb aimed at a person".

    The clearance is searched and verified rather than assumed. Placing B
    perpendicular to A's opening facing is not sufficient -- A walks and turns,
    and a wide swing crosses the gap. The first version did exactly that and
    produced negatives with 0.00 TL wrist-to-head clearance: strikes, mislabelled
    harmless. Offsets are now tried outward until the whole clip stays clear, and
    the composition is discarded if none does.
    """
    n = min(len(dyad_a.t), len(dyad_b.t))
    if n < 40:
        return None
    a_xyz, b_xyz = dyad_a.xyz[:n].copy(), dyad_b.xyz[:n].copy()
    scale = 0.5 * (dyad_a.torso_length + dyad_b.torso_length)

    ahead = facing_vector(a_xyz)[0]
    side = np.array([ahead[2], 0.0, -ahead[0]])          # perpendicular, horizontal
    norm = np.linalg.norm(side)
    if norm < 1e-6:
        return None
    side /= norm

    for offset in (2.0, 2.6, 3.2, 3.8):
        for sign in (1.0, -1.0):
            target = mid_hip(a_xyz[0]) + side * sign * offset * scale
            placed = b_xyz + (target - mid_hip(b_xyz[0]))
            stacked = np.stack([a_xyz, placed], axis=1).astype(np.float32)

            if limb_clearance(stacked, scale) < MIN_BENIGN_CLEARANCE_TL:
                continue
            # Still has to be a dyad at all: beyond striking range the pair is
            # pruned before the model ever sees it, so the sample is wasted.
            gap = np.linalg.norm(mid_hip(a_xyz) - mid_hip(placed), axis=-1) / scale
            if float(np.median(gap)) > DYAD_MAX_DIST_TL - 0.3:
                continue

            return Dyad(
                xyz=stacked,
                t=dyad_a.t[:n].copy(),
                action=dyad_a.action,
                label=0,
                name=f"{dyad_a.name}_beside{offset}",
                onset_frame=None,
            )
    return None


def build() -> list[Dyad]:
    dyads: list[Dyad] = []

    # 1. Native matched pairs -- no placement solved, so nothing to get wrong.
    for a, b, action in NATIVE_PAIRS:
        for t in trials_for(a):
            ca = as_clip(a, t, action, 0)
            cb = as_clip(b, t, action, 0)
            if ca is None or cb is None:
                continue
            d = native_dyad(ca, cb, action, 0, f"cmu{a}{b}_{t:02d}")
            if d:
                dyads.append(d)
    print(f"  native pairs: {len(dyads)}")

    defenders = [
        c for s in DEFENDER_SUBJECTS for t in trials_for(s)[:4]
        if (c := as_clip(s, t, "defender", 0)) is not None
    ]
    if not defenders:
        print("  WARNING: no defender clips loaded; skipping composed dyads")
        return dyads

    # 2. Composed strikes.
    before = len(dyads)
    for subj in (144, 74):
        action, label = SINGLES[subj]
        for t in trials_for(subj)[:12]:
            atk = as_clip(subj, t, action, label)
            if atk is None:
                continue
            for dfd in defenders[:2]:
                d = compose_strike_dyad(atk, dfd, action=action,
                                        name=f"cmu{subj}_{t:02d}_vs_{dfd.name}")
                if d:
                    dyads.append(d)
                    break        # one plausible composition per attacker clip
    print(f"  composed strikes: {len(dyads) - before}")

    # 3. Object-directed motion with a bystander to the side.
    before = len(dyads)
    for subj in (10, 11, 81):
        action, label = SINGLES[subj]
        for t in trials_for(subj)[:8]:
            actor = as_clip(subj, t, action, 0)
            if actor is None:
                continue
            for dfd in defenders[:2]:
                d = place_beside(actor, dfd)
                if d:
                    d.action = action
                    d.name = f"cmu{subj}_{t:02d}_{dfd.name}_beside"
                    dyads.append(d)
                    break
    print(f"  object-directed negatives: {len(dyads) - before}")

    # 4. Benign face-to-face pairs from the martial-arts stance clips: two people
    #    squared up at striking distance and not fighting.
    before = len(dyads)
    for i, ca in enumerate(defenders[:3]):
        for cb in defenders[:3]:
            if ca.name == cb.name:
                continue
            for sep in (1.7, 2.5):
                d = compose_benign_dyad(ca, cb, separation_tl=sep,
                                        action="squared_up",
                                        name=f"{ca.name}_{cb.name}_sep{sep}")
                if d:
                    dyads.append(d)
    print(f"  squared-up negatives: {len(dyads) - before}")

    pos = sum(d.label for d in dyads)
    print(f"  TOTAL {len(dyads)} dyads: {pos} positive, {len(dyads) - pos} negative")
    return dyads


def clearance_2d(xy: np.ndarray) -> float:
    """Closest a wrist gets to the other person's head *in the image*, in
    torso-lengths.

    3D clearance is not sufficient. Perspective collapses depth, so a bystander
    placed three torso-lengths to the side can still project their head onto the
    actor's wrist. That ambiguity is genuine and will occur in deployment -- but
    as a *training label* it is poison, because it asserts that a wrist arriving
    at a head is confidently benign. Views where it happens are dropped instead.
    """
    a, b = xy[:, 0], xy[:, 1]
    sh = np.linalg.norm(
        xy[:, :, KP.L_SHOULDER] - xy[:, :, KP.R_SHOULDER], axis=-1
    ).mean()
    hips = xy[:, :, [KP.L_HIP, KP.R_HIP]].mean(2)
    shoulders = xy[:, :, [KP.L_SHOULDER, KP.R_SHOULDER]].mean(2)
    scale = float(np.median(np.linalg.norm(shoulders - hips, axis=-1)))
    if not np.isfinite(scale) or scale < 1e-3:
        return 0.0
    best = np.inf
    for src, dst in ((a, b), (b, a)):
        for w in (KP.L_WRIST, KP.R_WRIST):
            d = np.linalg.norm(src[:, w] - dst[:, KP.NOSE], axis=-1) / scale
            d = d[np.isfinite(d)]
            if len(d):
                best = min(best, float(d.min()))
    return best


def render(dyads: list[Dyad], out: Path, n_views: int, seed: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written = 0
    dropped = 0
    for d in dyads:
        for i, view in enumerate(sample_views(n_views, rng=rng)):
            T, P = d.xyz.shape[0], d.xyz.shape[1]
            proj = reproject(
                d.xyz.reshape(T * P, 13, 3),
                elevation_deg=view.elevation_deg, azimuth_deg=view.azimuth_deg,
                focal=view.focal, roll_deg=view.roll_deg,
            )
            xy = proj.uv.reshape(T, P, 13, 2).astype(np.float32)
            if not np.isfinite(xy).all():
                continue
            # A negative whose 2D projection puts a wrist on a head is ambiguous,
            # not benign. Drop the view rather than assert a label we cannot
            # justify from what the model actually sees.
            if d.label == 0 and clearance_2d(xy) < MIN_BENIGN_CLEARANCE_TL:
                dropped += 1
                continue
            np.savez_compressed(
                out / f"{d.name}_v{i}.npz",
                xy=xy, conf=np.ones((T, P, 13), np.float32),
                t=d.t.astype(np.float32),
                label=np.int64(d.label), action=d.action, source="mocap",
                fps=np.float32(1.0 / np.median(np.diff(d.t))),
                width=np.int64(1280), height=np.int64(720),
                onset_frame=np.int64(-1 if d.onset_frame is None else d.onset_frame),
                composed=np.int64(int(d.composed)),
                schema_version=np.int64(1),
            )
            written += 1
    if dropped:
        print(f"  dropped {dropped} views where a negative projected as a strike")
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mocap/clips")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    dyads = build()
    if not dyads:
        print("no dyads built")
        return 1
    n = render(dyads, Path(args.out), args.views, args.seed)
    print(f"wrote {n} clips to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
