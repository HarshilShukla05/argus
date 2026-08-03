"""Clips -> dyad feature windows, the model's actual training input.

This runs the *same* code path as deployment -- `TrackStore` and
`DyadExtractor`, not a reimplementation. Anything else and the model trains on
features that differ subtly from the ones it will be served, which is a class of
bug that is invisible until it destroys production accuracy.

Labelling and its limits
------------------------
D6 requires onset-aligned window labels: a window is positive from the first one
containing any post-onset frame. NTU carries no onset annotation -- clips are
trimmed and labelled at clip level -- so a true onset cannot be recovered.

The approximation used here derives an **action interval** from whole-body
motion energy and labels windows by their overlap with it. Two properties make
this defensible rather than circular:

* Motion energy is computed from raw joint displacement, *not* from the dyad
  features the model reads, so the label is not a function of the input.
* It is deliberately conservative: the interval is the contiguous span above a
  fraction of peak energy, so quiet lead-in and lead-out frames become negatives
  even inside a positive clip.

It remains an approximation, and it is the reason mocap matters: mocap has
frame-exact onsets and can satisfy D6 properly. NTU numbers are therefore
trustworthy for *discrimination* (can it tell a punch from a hug) and only
indicative for *latency*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from argus.core.dyad import (
    DyadExtractor, N_DYAD_FEATURES, RELATIONAL_FEATURE_NAMES,
)
from argus.core.normalize import TrackStore
from argus.core.schema import (
    DYAD_MAX_DIST_TL, HIPS, NUM_KP, SHOULDERS, Person, WINDOW_FRAMES,
)

#: NTU records at 30 fps; deployment runs the temporal model at 15. Training on
#: 30 fps windows would teach the model a frame rate it will never see.
DEFAULT_TARGET_FPS = 15.0


def _absent_dyad_features() -> np.ndarray:
    """Feature vector meaning "no pair is interacting in this frame".

    A zero vector is the wrong encoding, and was actively harmful. Every
    distance in the relational block is in torso-lengths, so zero reads as
    *bodies touching, wrist at head* -- the most alarming state the model can
    see. Frames where a pair drifts beyond the prune distance were therefore
    encoded as maximum threat, which is precisely how composed negatives placed
    2-4 torso-lengths apart came to look like strikes.

    Absence is encoded instead as "far apart, nothing moving": distances pinned
    at the prune threshold, every rate and velocity zero.
    """
    v = np.zeros(N_DYAD_FEATURES, np.float32)
    for i, name in enumerate(RELATIONAL_FEATURE_NAMES):
        if name == "dist" or ("_to_" in name and not name.endswith("_rate")):
            v[i] = DYAD_MAX_DIST_TL
    return v


#: Constant; computed once.
ABSENT_DYAD = _absent_dyad_features()


@dataclass(slots=True)
class WindowSet:
    """Windows extracted from one clip, with everything eval needs later."""

    x: np.ndarray            # (N, T, F) float32
    y_now: np.ndarray        # (N,) float32
    y_anticipate: np.ndarray # (N,) float32
    time_to_onset: np.ndarray  # (N,) float32, +inf where no onset
    clip_id: str
    action: str
    label: int
    source: str = "unknown"


def _motion_energy(xy: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-frame mean joint speed across all people, in torso-lengths/second.

    Deliberately independent of the dyad feature extractor: if the label were
    derived from the same signal the model consumes, the model could satisfy it
    by learning the labelling rule rather than the behaviour.
    """
    T = xy.shape[0]
    if T < 2:
        return np.zeros(T, np.float32)

    torso = np.linalg.norm(
        xy[:, :, list(SHOULDERS)].mean(2) - xy[:, :, list(HIPS)].mean(2), axis=-1
    )
    scale = np.nanmedian(torso)
    if not np.isfinite(scale) or scale < 1e-3:
        scale = 1.0

    dt = np.diff(t, prepend=t[0] - (t[1] - t[0]))
    d = np.zeros_like(xy)
    d[1:] = xy[1:] - xy[:-1]
    speed = np.linalg.norm(d, axis=-1) / scale          # (T, P, J)
    flat = speed.reshape(T, -1)
    # A frame where every joint is occluded has no defined speed. Treat it as
    # zero energy rather than letting NaN propagate into the interval search.
    valid = np.isfinite(flat).any(axis=1)
    per_frame = np.zeros(T, np.float64)
    per_frame[valid] = np.nanmean(flat[valid], axis=1)
    return np.nan_to_num(per_frame / np.maximum(dt, 1e-3)).astype(np.float32)


def action_interval(xy: np.ndarray, t: np.ndarray, frac: float = 0.35) -> tuple[int, int]:
    """Contiguous frame span around peak motion energy.

    Returns (start, end) inclusive-exclusive. Widening `frac` admits more of the
    lead-in as positive; the default keeps labels tight, preferring to call an
    ambiguous frame negative.
    """
    e = _motion_energy(xy, t)
    if e.size == 0 or not np.isfinite(e).any() or e.max() <= 0:
        return 0, len(t)
    # Light smoothing so a single noisy frame cannot define the interval.
    k = min(5, len(e) if len(e) % 2 else len(e) - 1)
    if k >= 3:
        e = np.convolve(e, np.ones(k) / k, mode="same")

    peak = int(np.argmax(e))
    thr = e[peak] * frac
    start = peak
    while start > 0 and e[start - 1] >= thr:
        start -= 1
    end = peak
    while end < len(e) - 1 and e[end + 1] >= thr:
        end += 1
    return start, end + 1


def _people(xy: np.ndarray, conf: np.ndarray, frame: int) -> list[Person]:
    out = []
    for p in range(xy.shape[1]):
        kp, kc = xy[frame, p], conf[frame, p]
        if not np.isfinite(kp[list(SHOULDERS)]).all() or not np.isfinite(kp[list(HIPS)]).all():
            continue
        finite = np.isfinite(kp).all(axis=1)
        if finite.sum() < 6:
            continue
        xs, ys = kp[finite, 0], kp[finite, 1]
        out.append(
            Person(
                track_id=p,
                xy=kp.astype(np.float32),
                conf=np.nan_to_num(kc).astype(np.float32),
                bbox=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
            )
        )
    return out


def clip_to_windows(
    xy: np.ndarray,
    conf: np.ndarray,
    t: np.ndarray,
    label: int,
    action: str,
    clip_id: str,
    *,
    source: str = "unknown",
    window: int = WINDOW_FRAMES,
    stride: int = 6,
    target_fps: float = DEFAULT_TARGET_FPS,
    anticipate_horizon_s: float = 3.0,
    roll_deg: float = 0.0,
) -> WindowSet | None:
    """Turn one clip into labelled dyad windows.

    Args:
        xy: (T, P, 13, 2) pixel coordinates, NaN where absent.
        label: 1 if the clip's action is violent.
        stride: Frames between window starts. Overlapping windows multiply the
            data but correlate it, so eval must split by *clip*, never window.
        roll_deg: Rotate the whole scene in the image plane, simulating camera
            roll. Most features are already translation- and scale-invariant by
            construction (D2), so jittering those would be a no-op -- but they
            are *not* rotation-invariant: `vertical_offset` is measured against
            the image y-axis and `squared_up` from a 2D cross product. Rolling
            the scene therefore produces a genuinely different view of the same
            behaviour, which is the one thing measurement showed we are short
            of: G2 failures are a generalisation gap across viewpoints and
            people (2.7% on training subjects against 12.7% on unseen ones),
            not a missing feature.
    """
    src_fps = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else target_fps
    step = max(1, int(round(src_fps / target_fps)))
    xy, conf, t = xy[::step], conf[::step], t[::step]

    if roll_deg:
        # Rotate about the scene centroid, not the origin: rotating about (0,0)
        # would translate the whole scene across the frame as a side effect,
        # which is a different (and, given scale/translation invariance,
        # inert) augmentation than the one intended.
        finite = np.isfinite(xy)
        if finite.any():
            centre = np.nanmean(xy[finite.all(-1)], axis=0)
            th = np.radians(roll_deg)
            c, s_ = np.cos(th), np.sin(th)
            rot = np.array([[c, -s_], [s_, c]], np.float32)
            xy = (xy - centre) @ rot.T + centre
    if len(t) < window + 1:
        return None

    lo, hi = action_interval(xy, t) if label else (len(t), len(t))

    store, extractor = TrackStore(), DyadExtractor()
    feats: list[np.ndarray] = []
    for i in range(len(t)):
        states = store.update(_people(xy, conf, i), float(t[i]))
        dyads = extractor.extract(states, float(t[i]))
        if dyads:
            # NTU mutual actions are two-person; take the closest pair so a
            # spurious third detection cannot displace the real interaction.
            feats.append(min(dyads.values(), key=lambda d: d.features[0]).features)
        else:
            feats.append(ABSENT_DYAD.copy())

    F = np.stack(feats)
    xs, yn, ya, tto = [], [], [], []
    for s in range(0, len(F) - window + 1, stride):
        e = s + window
        xs.append(F[s:e])
        # D6: positive from the first window containing any post-onset frame.
        yn.append(1.0 if label and e > lo and s < hi else 0.0)
        if label and s < lo:
            gap = float(t[min(lo, len(t) - 1)] - t[e - 1])
            ya.append(1.0 if 0.0 <= gap <= anticipate_horizon_s else 0.0)
            tto.append(max(gap, 0.0))
        else:
            ya.append(float(yn[-1]))
            tto.append(0.0 if yn[-1] else np.inf)

    if not xs:
        return None
    return WindowSet(
        x=np.stack(xs).astype(np.float32),
        y_now=np.array(yn, np.float32),
        y_anticipate=np.array(ya, np.float32),
        time_to_onset=np.array(tto, np.float32),
        clip_id=clip_id,
        action=action,
        label=label,
        source=source,
    )
