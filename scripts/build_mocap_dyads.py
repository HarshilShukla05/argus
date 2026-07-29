"""Compose motion capture into two-person dyads and render them as CCTV clips.

    python scripts/build_mocap_dyads.py --src data/mocap/raw --out data/mocap/clips

Mocap supplies what NTU cannot: real strikes at real speed (D17). This turns
single-person captures into the pairs Argus actually classifies, projects them
through the same synthetic-camera pipeline used for NTU, and writes clips in the
standard npz format so training consumes them identically.
"""

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.data.compose import (  # noqa: E402
    Dyad, compose_benign_dyad, compose_strike_dyad, native_dyad,
)
from argus.data.mocap import load_directory  # noqa: E402
from argus.data.reproject import reproject, sample_views  # noqa: E402

#: Passive clips usable as the person being struck. A defender who is themselves
#: mid-strike produces a mutual exchange, which is a different label.
DEFENDERS = ("FightingIdle", "SwordIdleLight", "SwordIdleMedium")

#: Pairs that are close, facing, and fast -- but not violent. These are the point
#: of the exercise: our worst measured failure is `high_five` at 25%, and the
#: model has never seen fast limbs at close range that mean no harm.
BENIGN_PAIRS = (
    ("FightingIdle", "FightingIdle", "squared_up"),
    ("ShadowBoxing", "FightingIdle", "shadow_boxing_pair"),
    ("ShadowBoxing", "SwordIdleLight", "shadow_boxing_pair"),
    ("SwordIdleLight", "SwordIdleMedium", "idle_pair"),
    ("FightingIdle", "SwordIdleLight", "idle_pair"),
)


def build(src: Path) -> list[Dyad]:
    clips = {c.name.replace("_mixamo", ""): c for c in load_directory(src)}
    if not clips:
        raise SystemExit(f"no FBX found under {src}")
    print(f"loaded {len(clips)} mocap clips")

    dyads: list[Dyad] = []

    # Genuine matched capture -- no placement solved, so it is the reference the
    # composed geometry was validated against.
    if "KnockOut_Winner" in clips and "KnockOut_Loser" in clips:
        d = native_dyad(
            clips["KnockOut_Winner"], clips["KnockOut_Loser"],
            "knock_over", 1, "knockout_native",
        )
        if d:
            dyads.append(d)
            print(f"  native: {d.name}")

    attackers = [n for n, c in clips.items() if c.label == 1]
    for atk, dfd in product(attackers, DEFENDERS):
        if atk == dfd or dfd not in clips:
            continue
        d = compose_strike_dyad(clips[atk], clips[dfd], name=f"{atk}_vs_{dfd}")
        if d:
            dyads.append(d)

    for a, b, action in BENIGN_PAIRS:
        if a not in clips or b not in clips:
            continue
        for sep in (1.8, 2.6):
            d = compose_benign_dyad(
                clips[a], clips[b], separation_tl=sep,
                action=action, name=f"{a}_{b}_sep{sep}",
            )
            if d:
                dyads.append(d)

    pos = sum(d.label for d in dyads)
    print(f"  composed {len(dyads)} dyads: {pos} positive, {len(dyads) - pos} negative")
    return dyads


def render(dyads: list[Dyad], out: Path, n_views: int, seed: int) -> int:
    """Project each dyad from several CCTV-like viewpoints and write npz clips."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written = 0

    for d in dyads:
        for i, view in enumerate(sample_views(n_views, rng=rng)):
            T, P = d.xyz.shape[0], d.xyz.shape[1]
            proj = reproject(
                d.xyz.reshape(T * P, 13, 3),
                elevation_deg=view.elevation_deg,
                azimuth_deg=view.azimuth_deg,
                focal=view.focal,
                roll_deg=view.roll_deg,
            )
            xy = proj.uv.reshape(T, P, 13, 2).astype(np.float32)
            if not np.isfinite(xy).all():
                continue

            np.savez_compressed(
                out / f"{d.name}_v{i}.npz",
                xy=xy,
                conf=np.ones((T, P, 13), np.float32),
                t=d.t.astype(np.float32),
                label=np.int64(d.label),
                action=d.action,
                source="mocap",
                fps=np.float32(1.0 / np.median(np.diff(d.t))),
                width=np.int64(1280), height=np.int64(720),
                # Frame-exact, unlike every other source we have. This is what
                # makes a latency number quotable at all (D9).
                onset_frame=np.int64(-1 if d.onset_frame is None else d.onset_frame),
                composed=np.int64(int(d.composed)),
                schema_version=np.int64(1),
            )
            written += 1
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/mocap/raw")
    ap.add_argument("--out", default="data/mocap/clips")
    ap.add_argument("--views", type=int, default=8,
                    help="CCTV viewpoints per dyad; mocap is scarce, so sample more")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dyads = build(Path(args.src))
    n = render(dyads, Path(args.out), args.views, args.seed)
    print(f"wrote {n} clips to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
