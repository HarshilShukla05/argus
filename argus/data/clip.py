"""The unified on-disk clip format that every dataset converter writes.

One `.npz` per clip. Every converter in this package -- NTU skeletons, RGB video
run through YOLO-pose, staged footage -- produces exactly this, so downstream
code never learns which dataset a sample came from.

Array layout
------------
``xy``    float32 (T, P, 13, 2)  pixel coordinates, NaN where the keypoint is absent
``conf``  float32 (T, P, 13)     per-keypoint confidence in [0, 1], 0 where absent
``t``     float32 (T,)           seconds from clip start, monotonically increasing

`P` is a *slot* count, not a headcount: slot `p` is one tracked identity for the
whole clip. A person who is not in frame at time `t` has ``xy[t, p] = NaN`` and
``conf[t, p] = 0``. `n_people` is the number of slots actually occupied, which
differs from `P` only when the caller asked for padding to a fixed width.

Presence invariant
------------------
A keypoint is present **iff its confidence is strictly positive**. So::

    isnan(xy).any(-1)  <==>  conf == 0

`harmonize()` enforces this and every writer runs it. Downstream code can
therefore test presence with a single cheap comparison on `conf` and never has
to reason about half-NaN coordinate pairs.

Note that this is *presence*, not *quality*. Low-confidence-but-present
keypoints are written through unchanged; thresholding at `MIN_KP_CONF` is a
modelling decision that belongs to `argus.core.normalize`, not to acquisition.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from argus.core.schema import NUM_KP, SCHEMA_VERSION

#: Values allowed in the `source` field. Keeps typos from silently creating a
#: fourth dataset that no filter will ever match.
SOURCES: Final[frozenset[str]] = frozenset({"ntu120", "rwf2000", "rlvs", "staged"})

#: Labels. Anything finer lives in `action`.
LABEL_NONVIOLENT: Final[int] = 0
LABEL_VIOLENT: Final[int] = 1

#: Keys that `Clip.save` always writes. `ClipIndex` relies on this set.
NPZ_KEYS: Final[tuple[str, ...]] = (
    "xy", "conf", "t", "label", "action", "source", "fps", "width", "height",
    "schema_version", "n_people", "clip_id", "group_id", "track_ids", "meta_json",
)


def harmonize(xy: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Force the presence invariant onto a raw ``(xy, conf)`` pair.

    A keypoint is kept only if it has a finite coordinate *and* positive
    confidence; otherwise both sides are zeroed out (NaN coordinate, 0 conf).

    Args:
        xy: (..., 2) float array of pixel coordinates.
        conf: (...,) float array of confidences.

    Returns:
        New float32 arrays ``(xy, conf)`` satisfying ``isnan(xy).any(-1) == (conf == 0)``.
    """
    xy = np.asarray(xy, dtype=np.float32).copy()
    conf = np.asarray(conf, dtype=np.float32).copy()
    if xy.shape[:-1] != conf.shape:
        raise ValueError(f"xy {xy.shape} and conf {conf.shape} are not aligned")

    absent = ~np.isfinite(xy).all(axis=-1) | ~(conf > 0.0)
    xy[absent] = np.nan
    conf[absent] = 0.0
    return xy, conf


@dataclass(slots=True)
class Clip:
    """One converted clip, in memory.

    Attributes:
        xy: (T, P, NUM_KP, 2) float32 pixel coordinates, NaN where absent.
        conf: (T, P, NUM_KP) float32 confidences, 0 where absent.
        t: (T,) float32 seconds from clip start.
        label: 0 non-violent, 1 violent.
        action: Fine-grained action name, e.g. "punch", "handshake".
        source: One of `SOURCES`.
        fps: Nominal frame rate the clip was sampled at.
        width: Frame width in pixels the coordinates are expressed in.
        height: Frame height in pixels.
        clip_id: Unique id; becomes the npz stem.
        group_id: Leakage group. Clips sharing a `group_id` must never be split
            across train/val/test -- synthetic re-projections of one NTU take,
            or several windows cut from one source video, share one group.
        track_ids: (P,) int64 identity of each slot, for provenance/auditing.
        n_people: Number of occupied slots (<= P; smaller only when padded).
        meta: Converter-specific extras, serialised to JSON on disk.
        schema_version: Copied from `argus.core.schema`.
    """

    xy: np.ndarray
    conf: np.ndarray
    t: np.ndarray
    label: int
    action: str
    source: str
    fps: float
    width: int
    height: int
    clip_id: str
    group_id: str = ""
    track_ids: np.ndarray | None = None
    n_people: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.xy = np.ascontiguousarray(self.xy, dtype=np.float32)
        self.conf = np.ascontiguousarray(self.conf, dtype=np.float32)
        self.t = np.ascontiguousarray(self.t, dtype=np.float32)

        if self.xy.ndim != 4 or self.xy.shape[2:] != (NUM_KP, 2):
            raise ValueError(f"xy must be (T, P, {NUM_KP}, 2), got {self.xy.shape}")
        if self.conf.shape != self.xy.shape[:3]:
            raise ValueError(f"conf must be {self.xy.shape[:3]}, got {self.conf.shape}")
        if self.t.shape != (self.xy.shape[0],):
            raise ValueError(f"t must be ({self.xy.shape[0]},), got {self.t.shape}")
        if self.label not in (LABEL_NONVIOLENT, LABEL_VIOLENT):
            raise ValueError(f"label must be 0 or 1, got {self.label!r}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {sorted(SOURCES)}, got {self.source!r}")
        if not self.action:
            raise ValueError("action must be a non-empty string")
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")

        p = self.xy.shape[1]
        if self.track_ids is None:
            self.track_ids = np.arange(p, dtype=np.int64)
        self.track_ids = np.ascontiguousarray(self.track_ids, dtype=np.int64)
        if self.track_ids.shape != (p,):
            raise ValueError(f"track_ids must be ({p},), got {self.track_ids.shape}")

        if self.n_people is None:
            self.n_people = p
        if not 0 <= self.n_people <= p:
            raise ValueError(f"n_people {self.n_people} outside [0, {p}]")
        if not self.group_id:
            self.group_id = self.clip_id

        self.label = int(self.label)
        self.width = int(self.width)
        self.height = int(self.height)
        self.fps = float(self.fps)
        self.n_people = int(self.n_people)

    # ---- shape shortcuts -------------------------------------------------
    @property
    def n_frames(self) -> int:
        return int(self.xy.shape[0])

    @property
    def n_slots(self) -> int:
        """`P`: the width of the person axis, including padding."""
        return int(self.xy.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.n_frames else 0.0

    def present(self) -> np.ndarray:
        """(T, P) bool: does this slot have at least one visible keypoint?"""
        return (self.conf > 0.0).any(axis=-1)

    # ---- io --------------------------------------------------------------
    def save(self, path: str | Path, *, compress: bool = True) -> Path:
        """Write this clip as a `.npz`, enforcing the presence invariant first.

        Args:
            path: Destination file. A `.npz` suffix is appended if missing.
            compress: Use `savez_compressed`. Skeleton data compresses ~4x.

        Returns:
            The path actually written.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)

        xy, conf = harmonize(self.xy, self.conf)
        payload = {
            "xy": xy,
            "conf": conf,
            "t": self.t,
            "label": np.int64(self.label),
            "action": np.str_(self.action),
            "source": np.str_(self.source),
            "fps": np.float32(self.fps),
            "width": np.int64(self.width),
            "height": np.int64(self.height),
            "schema_version": np.int64(self.schema_version),
            "n_people": np.int64(self.n_people),
            "clip_id": np.str_(self.clip_id),
            "group_id": np.str_(self.group_id),
            "track_ids": self.track_ids,
            "meta_json": np.str_(json.dumps(self.meta, sort_keys=True, default=str)),
        }
        writer = np.savez_compressed if compress else np.savez
        writer(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Clip:
        """Read a clip written by `save`.

        Raises:
            ValueError: If `schema_version` on disk is newer than this build.
        """
        path = Path(path)
        with np.load(path, allow_pickle=False) as z:
            version = int(z["schema_version"])
            if version > SCHEMA_VERSION:
                raise ValueError(
                    f"{path.name} was written by schema_version {version}, "
                    f"this build understands at most {SCHEMA_VERSION}"
                )
            return cls(
                xy=z["xy"],
                conf=z["conf"],
                t=z["t"],
                label=int(z["label"]),
                action=str(z["action"]),
                source=str(z["source"]),
                fps=float(z["fps"]),
                width=int(z["width"]),
                height=int(z["height"]),
                clip_id=str(z["clip_id"]),
                group_id=str(z["group_id"]),
                track_ids=z["track_ids"],
                n_people=int(z["n_people"]),
                meta=json.loads(str(z["meta_json"])),
                schema_version=version,
            )


def pad_people(
    xy: np.ndarray, conf: np.ndarray, max_people: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pad or truncate the person axis to a fixed width `max_people`.

    Padding slots are fully absent (NaN / 0). Truncation keeps the slots with the
    most visible frames, which is the right tie-break when a tracker has spawned
    ghost tracks on background clutter.

    Args:
        xy: (T, P, NUM_KP, 2).
        conf: (T, P, NUM_KP).
        max_people: Target width of the person axis.

    Returns:
        ``(xy, conf)`` with person axis exactly `max_people` wide.
    """
    if max_people < 0:
        raise ValueError("max_people must be non-negative")
    t, p = xy.shape[0], xy.shape[1]

    if p > max_people:
        visible = (conf > 0.0).any(axis=-1).sum(axis=0)          # (P,)
        keep = np.argsort(-visible, kind="stable")[:max_people]
        keep = np.sort(keep)
        return xy[:, keep], conf[:, keep]

    if p < max_people:
        pad = max_people - p
        xy = np.concatenate([xy, np.full((t, pad, NUM_KP, 2), np.nan, np.float32)], axis=1)
        conf = np.concatenate([conf, np.zeros((t, pad, NUM_KP), np.float32)], axis=1)
    return xy, conf


def stack_people(
    per_slot_xy: Iterable[np.ndarray], per_slot_conf: Iterable[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-person ``(T, NUM_KP, 2)`` / ``(T, NUM_KP)`` arrays onto a person axis.

    Returns:
        ``(xy, conf)`` of shape (T, P, NUM_KP, 2) and (T, P, NUM_KP). With no
        inputs the person axis is zero-wide, which is a legal (if useless) clip.
    """
    xs = list(per_slot_xy)
    cs = list(per_slot_conf)
    if len(xs) != len(cs):
        raise ValueError(f"got {len(xs)} xy arrays but {len(cs)} conf arrays")
    if not xs:
        return (
            np.zeros((0, 0, NUM_KP, 2), np.float32),
            np.zeros((0, 0, NUM_KP), np.float32),
        )
    xy = np.stack(xs, axis=1).astype(np.float32)
    conf = np.stack(cs, axis=1).astype(np.float32)
    return xy, conf


def describe(clip: Clip) -> Mapping[str, Any]:
    """Small human-readable summary, used by CLIs and test failure messages."""
    return {
        "clip_id": clip.clip_id,
        "source": clip.source,
        "action": clip.action,
        "label": clip.label,
        "frames": clip.n_frames,
        "slots": clip.n_slots,
        "n_people": clip.n_people,
        "fps": clip.fps,
        "duration_s": round(clip.duration_s, 3),
        "visible_frac": float((clip.conf > 0).mean()) if clip.conf.size else 0.0,
    }
