"""RGB video -> Argus clips, via YOLO11-pose + ByteTrack.

Covers RWF-2000, RLVS and our own staged footage: anything that arrives as a
video file rather than as pre-annotated skeletons. Frames go through
`yolo11n-pose.pt` with `model.track(persist=True)`, COCO-17 keypoints are
gathered down to Argus's 13 via `COCO17_TO_ARGUS13`, and the result is written in
exactly the same npz format the NTU converter produces.

Time comes from the container
-----------------------------
`t` is read from `cv2.CAP_PROP_POS_MSEC`, not from ``frame_index / fps``, for the
same reason `argus.core.schema.Frame` insists on it: variable-frame-rate encodes
and dropped frames are normal, and deriving velocity from an index silently
corrupts every kinematic feature when they happen. If the container reports a
non-monotonic or absent timestamp we fall back to the index and record that in
the clip's metadata, so it is visible rather than assumed.

Tracker behaviour -- read this before trusting the person axis
--------------------------------------------------------------
ByteTrack gives us identities, not truth. The contract this module implements:

* **One ByteTrack id == one slot** on the person axis, for the whole clip.
  Slots are ordered by first appearance, then by id, so output is deterministic.
* **Entering and leaving mid-clip is represented, not smoothed.** Frames before
  a person appears and after they leave are NaN with confidence 0. Nothing is
  interpolated or held; a gap in the data stays a gap.
* **ID switches are NOT repaired.** If ByteTrack loses a person through an
  occlusion and re-acquires them as a new id, that is two slots whose presence
  intervals are disjoint. We do not re-identify -- appearance re-ID is a
  separate problem with its own failure modes, and quietly stitching tracks
  would fabricate motion across the gap. Instead every suspected switch is
  *counted and reported* in `TrackReport.suspected_id_switches` and in the npz
  metadata, so a downstream consumer can filter or repair with full knowledge.
* **ID swaps between two people who cross** are invisible to any purely
  geometric check and are therefore *not* detected. This is a real, unmitigated
  failure mode of the pipeline; it inflates apparent inter-person velocity for
  one or two frames around the crossing.
* **Short tracks are dropped** (`min_track_frames`), because a 1-2 frame track
  is nearly always clutter, and a slot that is empty 99% of the time wastes the
  person axis.

Verified against the installed stack
------------------------------------
ultralytics 8.4 ships `cfg/trackers/bytetrack.yaml`; `Model.track` takes
`persist`; `Results.keypoints` exposes `.xy` (N, 17, 2) and `.conf` (N, 17);
`Results.boxes.id` carries the track ids (None when tracking produced none).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple, Protocol

import cv2
import numpy as np

from argus.core.schema import COCO17_TO_ARGUS13, NUM_KP
from argus.data.clip import Clip, harmonize, pad_people, stack_people

log = logging.getLogger(__name__)

NUM_COCO_KP: Final[int] = 17

#: Sources this module produces. `staged` is our own footage.
VIDEO_SOURCES: Final[frozenset[str]] = frozenset({"rwf2000", "rlvs", "staged"})

#: RWF-2000 and RLVS both ship `Fight`/`NonFight`-style directory names. Mapping
#: them here keeps the label out of positional arguments at the call site.
DIRECTORY_LABELS: Final[dict[str, tuple[str, int]]] = {
    "fight": ("fight", 1),
    "fights": ("fight", 1),
    "violence": ("fight", 1),
    "violent": ("fight", 1),
    "nonfight": ("non_fight", 0),
    "non_fight": ("non_fight", 0),
    "nonviolence": ("non_fight", 0),
    "nonviolent": ("non_fight", 0),
    "non-violence": ("non_fight", 0),
}


class Detection(NamedTuple):
    """One tracked person in one frame, still in COCO-17 topology.

    Attributes:
        track_id: Tracker-assigned identity. Stable across frames, not across
            occlusions.
        xy: (17, 2) float32 pixel coordinates in COCO order.
        conf: (17,) float32 per-keypoint confidence in [0, 1].
    """

    track_id: int
    xy: np.ndarray
    conf: np.ndarray


class PoseTracker(Protocol):
    """A per-frame multi-person pose tracker.

    Factored out as a protocol so the conversion logic -- which is where the
    interesting bugs live -- can be tested end to end without loading weights or
    depending on detector behaviour on synthetic imagery.
    """

    def reset(self) -> None:
        """Forget all track state. Called once at the start of each video."""

    def __call__(self, frame: np.ndarray) -> Sequence[Detection]:
        """Detect and track in one BGR frame."""


@dataclass(slots=True)
class YoloPoseTracker:
    """`PoseTracker` backed by ultralytics YOLO-pose with ByteTrack.

    Attributes:
        weights: Path to the pose checkpoint.
        tracker: Tracker config name, resolved by ultralytics.
        imgsz: Inference size.
        conf: Detection confidence floor.
        iou: NMS IoU threshold.
        device: torch device string; None lets ultralytics choose (MPS here).
        half: FP16 inference. Off by default -- MPS half precision has been a
            source of silent NaNs.
    """

    weights: str | Path = "yolo11n-pose.pt"
    tracker: str = "bytetrack.yaml"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.7
    device: str | None = None
    half: bool = False
    _model: Any = field(default=None, init=False, repr=False)

    def _ensure(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO  # imported lazily: ~2 s and pulls in torch

            self._model = YOLO(str(self.weights))
        return self._model

    def reset(self) -> None:
        """Drop ByteTrack state so the next video starts from track id 1.

        `persist=False` on the first frame of a video is what tells ultralytics
        to rebuild the tracker; without it, ids leak across videos and every
        clip after the first gets meaningless slot ids.
        """
        model = self._ensure()
        for predictor_attr in ("predictor",):
            predictor = getattr(model, predictor_attr, None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []

    def __call__(self, frame: np.ndarray) -> Sequence[Detection]:
        model = self._ensure()
        results = model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        if not results:
            return ()
        return _detections_from_result(results[0])


def _detections_from_result(result: Any) -> list[Detection]:
    """Pull `(track_id, xy, conf)` triples out of one ultralytics `Results`.

    Detections without a track id are dropped: an untracked box has no identity
    to put in a slot, and ByteTrack only withholds an id for boxes it considers
    unconfirmed.
    """
    kps = getattr(result, "keypoints", None)
    boxes = getattr(result, "boxes", None)
    if kps is None or boxes is None or getattr(boxes, "id", None) is None:
        return []

    xy = np.asarray(kps.xy.cpu().numpy() if hasattr(kps.xy, "cpu") else kps.xy, np.float32)
    if kps.conf is None:
        conf = np.ones(xy.shape[:2], np.float32)
    else:
        raw = kps.conf
        conf = np.asarray(raw.cpu().numpy() if hasattr(raw, "cpu") else raw, np.float32)
    ids = boxes.id
    ids = np.asarray(ids.cpu().numpy() if hasattr(ids, "cpu") else ids).astype(np.int64)

    out: list[Detection] = []
    for i, tid in enumerate(ids):
        if xy.shape[1] != NUM_COCO_KP:
            raise ValueError(
                f"pose model returned {xy.shape[1]} keypoints, expected {NUM_COCO_KP}; "
                "COCO17_TO_ARGUS13 only applies to a COCO-17 model"
            )
        out.append(Detection(int(tid), xy[i], conf[i]))
    return out


def coco17_to_argus13(xy: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gather COCO-17 keypoints down to Argus's 13.

    Args:
        xy: (..., 17, 2) pixel coordinates.
        conf: (..., 17) confidences.

    Returns:
        ``(xy13, conf13)`` in `argus.core.schema.KP` order.

    Raises:
        ValueError: If the keypoint axis is not 17 long.
    """
    xy = np.asarray(xy, np.float32)
    conf = np.asarray(conf, np.float32)
    if xy.shape[-2:] != (NUM_COCO_KP, 2):
        raise ValueError(f"xy must end in ({NUM_COCO_KP}, 2), got {xy.shape}")
    if conf.shape[-1] != NUM_COCO_KP:
        raise ValueError(f"conf must end in ({NUM_COCO_KP},), got {conf.shape}")
    return np.take(xy, COCO17_TO_ARGUS13, axis=-2), np.take(conf, COCO17_TO_ARGUS13, axis=-1)


# --------------------------------------------------------------------------
# Frame source
# --------------------------------------------------------------------------
class FrameInfo(NamedTuple):
    """One decoded frame.

    Attributes:
        index: Frame index in the source video (not in the kept subsequence).
        pos_s: Container presentation time in seconds, NaN if unavailable.
        frame: BGR image as decoded.
    """

    index: int
    pos_s: float
    frame: np.ndarray


@dataclass(slots=True)
class VideoMeta:
    """What the container claims about itself."""

    width: int
    height: int
    fps: float
    n_frames: int


def iter_frames(path: str | Path, *, stride: int = 1) -> Iterator[FrameInfo]:
    """Decode a video, yielding every `stride`-th frame with its raw timestamp.

    `pos_s` is read *after* `cap.read()`. Measured against the FFMPEG backend in
    this environment, that yields the presentation time of the frame just
    returned (0, 1/fps, 2/fps, ...), whereas querying before the read repeats
    0 for the first two frames. Backends differ here, which is exactly why the
    value is left raw: `resolve_times` decides whether the resulting sequence is
    trustworthy, and falls back to the frame index if it is not.

    Args:
        path: Video file.
        stride: Keep one frame in `stride`. Frames are still decoded (you cannot
            seek reliably in a long-GOP encode) but only kept every `stride`.

    Yields:
        `FrameInfo(index, pos_s, frame)`; `pos_s` is NaN when the container gave
        no usable value.

    Raises:
        OSError: If the file cannot be opened.
        ValueError: If `stride` < 1.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not ok:
                break
            if index % stride == 0:
                pos_s = float(pos_ms) / 1000.0 if np.isfinite(pos_ms) else float("nan")
                yield FrameInfo(index, pos_s, frame)
            index += 1
    finally:
        cap.release()


def resolve_times(
    indices: Sequence[int], pos_s: Sequence[float], fps: float
) -> tuple[np.ndarray, bool]:
    """Turn raw container timestamps into a clean `t` axis.

    The container's clock is used only if every value is finite and the sequence
    is *strictly* increasing. Strictly, not merely non-decreasing: a repeated
    timestamp means the decoder is not reporting per-frame presentation times,
    and a zero dt would blow up any velocity computed downstream. Otherwise we
    fall back to ``index / fps`` -- and say so, because a clip whose `t` is a
    fiction should not be silently mixed in with clips whose `t` is measured.

    Args:
        indices: Source frame indices of the kept frames.
        pos_s: Raw presentation times in seconds; NaN where unavailable.
        fps: Container frame rate; 0 if unknown.

    Returns:
        ``(t, from_container)`` where `t` is float32 seconds from clip start.
    """
    idx = np.asarray(indices, np.float64)
    raw = np.asarray(pos_s, np.float64)

    usable = (
        raw.size > 1
        and bool(np.isfinite(raw).all())
        and bool((np.diff(raw) > 0.0).all())
    )
    if usable:
        return (raw - raw[0]).astype(np.float32), True
    if fps > 0:
        return ((idx - idx[0]) / fps).astype(np.float32), False
    return np.arange(idx.size, dtype=np.float32), False


def probe_video(path: str | Path) -> VideoMeta:
    """Read width/height/fps/frame-count without decoding the whole file.

    `n_frames` is the container's claim and is routinely wrong; the converter
    uses the count it actually decoded.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoMeta(
            width=width,
            height=height,
            fps=fps if fps > 0 else 0.0,
            n_frames=max(n_frames, 0),
        )
    finally:
        cap.release()


# --------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------
@dataclass(slots=True)
class VideoConfig:
    """Knobs for video -> Argus conversion.

    Attributes:
        stride: Temporal subsample. RWF-2000 is 30 fps and Argus runs at
            `TARGET_FPS` 15, so stride 2 is the natural setting there.
        max_people: Fixed width for the person axis, or None to size it to the
            number of surviving tracks.
        min_track_frames: Tracks seen in fewer frames than this are discarded.
        min_keypoint_conf: Keypoints below this are marked absent. Default 0
            keeps the detector's raw output; thresholding at
            `schema.MIN_KP_CONF` is a modelling choice that belongs downstream.
        fps_override: Use this instead of the container's fps in the npz header.
        max_frames: Stop after this many kept frames. Guards against a mislabelled
            hour-long file in a directory of 5 s clips.
    """

    stride: int = 1
    max_people: int | None = None
    min_track_frames: int = 3
    min_keypoint_conf: float = 0.0
    fps_override: float | None = None
    max_frames: int | None = None


@dataclass(slots=True)
class TrackReport:
    """Diagnostics for one converted video. Also stored in the clip metadata.

    Attributes:
        n_frames: Frames actually decoded and kept.
        n_tracks_raw: Distinct tracker ids seen.
        n_tracks_kept: Slots in the output.
        n_tracks_dropped_short: Tracks discarded by `min_track_frames`.
        n_tracks_dropped_overflow: Tracks discarded by `max_people`.
        suspected_id_switches: Count of kept tracks that begin after frame 0 and
            within `switch_window` frames of another kept track ending. That is
            the signature of an occlusion re-acquisition. It is a *heuristic*:
            two people genuinely swapping places at a doorway score the same.
        frames_with_no_detection: Frames where the tracker returned nothing.
        max_concurrent: Largest number of simultaneously visible people.
        timestamps_from_container: False means `t` was derived from the frame
            index because the container gave no usable presentation times.
    """

    n_frames: int = 0
    n_tracks_raw: int = 0
    n_tracks_kept: int = 0
    n_tracks_dropped_short: int = 0
    n_tracks_dropped_overflow: int = 0
    suspected_id_switches: int = 0
    frames_with_no_detection: int = 0
    max_concurrent: int = 0
    timestamps_from_container: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "n_tracks_raw": self.n_tracks_raw,
            "n_tracks_kept": self.n_tracks_kept,
            "n_tracks_dropped_short": self.n_tracks_dropped_short,
            "n_tracks_dropped_overflow": self.n_tracks_dropped_overflow,
            "suspected_id_switches": self.suspected_id_switches,
            "frames_with_no_detection": self.frames_with_no_detection,
            "max_concurrent": self.max_concurrent,
            "timestamps_from_container": self.timestamps_from_container,
        }


class VideoConversion(NamedTuple):
    clip: Clip
    report: TrackReport


#: Frames between one track ending and another starting for the pair to look
#: like an occlusion re-acquisition rather than two unrelated people.
SWITCH_WINDOW_FRAMES: Final[int] = 15


def _count_suspected_switches(
    first: np.ndarray, last: np.ndarray, *, window: int = SWITCH_WINDOW_FRAMES
) -> int:
    """Count track starts that closely follow another track's end.

    Args:
        first: (P,) first frame index each track was seen.
        last: (P,) last frame index each track was seen.
        window: Maximum gap, in frames, still considered a re-acquisition.

    Returns:
        Number of tracks that look like the continuation of another one.
    """
    n = int(first.shape[0])
    count = 0
    for j in range(n):
        if first[j] == 0:
            continue  # present from the start: nothing to have switched from
        if any(0 <= int(first[j]) - int(last[i]) <= window for i in range(n) if i != j):
            count += 1
    return count


def assemble_clip(
    per_frame: Sequence[Sequence[Detection]],
    times: Sequence[float],
    *,
    label: int,
    action: str,
    source: str,
    fps: float,
    width: int,
    height: int,
    clip_id: str,
    group_id: str = "",
    cfg: VideoConfig | None = None,
    extra_meta: dict[str, Any] | None = None,
    timestamps_from_container: bool = True,
) -> VideoConversion:
    """Turn per-frame detections into one `Clip`, applying the track policy.

    Split out from `convert_video` so the policy -- slot assignment, short-track
    pruning, switch counting -- is testable without decoding anything.

    Args:
        per_frame: `per_frame[i]` is the detections in kept frame `i`.
        times: Seconds from clip start, one per kept frame.
        label: 0 or 1.
        action: Fine-grained action name.
        source: One of `VIDEO_SOURCES`.
        fps: Effective frame rate after `cfg.stride`.
        width: Frame width in pixels.
        height: Frame height in pixels.
        clip_id: Output id.
        group_id: Leakage group; defaults to `clip_id`.
        cfg: Track policy settings.
        extra_meta: Merged into the clip metadata.
        timestamps_from_container: Recorded in the report and metadata.

    Returns:
        `VideoConversion(clip, report)`. A clip with zero occupied slots is
        returned rather than raised on -- an empty result is a real outcome for
        a video with no visible people, and the caller decides what to do.
    """
    cfg = cfg or VideoConfig()
    if len(per_frame) != len(times):
        raise ValueError(f"{len(per_frame)} frames but {len(times)} timestamps")
    if source not in VIDEO_SOURCES:
        raise ValueError(f"source must be one of {sorted(VIDEO_SOURCES)}, got {source!r}")

    n = len(per_frame)
    report = TrackReport(n_frames=n, timestamps_from_container=timestamps_from_container)

    # First appearance decides slot order; ties broken by id for determinism.
    first_seen: dict[int, int] = {}
    for i, dets in enumerate(per_frame):
        for det in dets:
            first_seen.setdefault(det.track_id, i)
        if not dets:
            report.frames_with_no_detection += 1
        report.max_concurrent = max(report.max_concurrent, len(dets))
    report.n_tracks_raw = len(first_seen)

    order = sorted(first_seen, key=lambda tid: (first_seen[tid], tid))
    slot_of = {tid: s for s, tid in enumerate(order)}

    xy = np.full((n, len(order), NUM_KP, 2), np.nan, np.float32)
    conf = np.zeros((n, len(order), NUM_KP), np.float32)
    for i, dets in enumerate(per_frame):
        for det in dets:
            k_xy, k_conf = coco17_to_argus13(det.xy, det.conf)
            if cfg.min_keypoint_conf > 0:
                k_conf = np.where(k_conf >= cfg.min_keypoint_conf, k_conf, 0.0)
            s = slot_of[det.track_id]
            xy[i, s] = k_xy
            conf[i, s] = k_conf
    xy, conf = harmonize(xy, conf)

    visible = (conf > 0.0).any(axis=-1)                                  # (T, P)
    keep = np.flatnonzero(visible.sum(axis=0) >= max(cfg.min_track_frames, 1))
    report.n_tracks_dropped_short = int(len(order) - keep.size)

    xy, conf, visible = xy[:, keep], conf[:, keep], visible[:, keep]
    track_ids = np.asarray([order[i] for i in keep], np.int64)

    # Presence interval per surviving track, used for the switch heuristic and
    # written out so a consumer can see exactly when each slot was occupied.
    idx = np.arange(n, dtype=np.int64)[:, None]
    first = np.where(visible, idx, n).min(axis=0) if keep.size else np.zeros(0, np.int64)
    last = np.where(visible, idx, -1).max(axis=0) if keep.size else np.zeros(0, np.int64)
    if keep.size:
        report.suspected_id_switches = _count_suspected_switches(first, last)

    if cfg.max_people is not None and xy.shape[1] > cfg.max_people:
        # Same tie-break as `pad_people`: keep the tracks visible in most frames.
        sel = np.sort(np.argsort(-visible.sum(axis=0), kind="stable")[: cfg.max_people])
        report.n_tracks_dropped_overflow = int(xy.shape[1] - sel.size)
        log.warning(
            "%s: %d tracks exceed max_people=%d, keeping the most-visible",
            clip_id, xy.shape[1], cfg.max_people,
        )
        xy, conf = xy[:, sel], conf[:, sel]
        track_ids, first, last = track_ids[sel], first[sel], last[sel]

    n_people = int(xy.shape[1])
    report.n_tracks_kept = n_people

    spans = [
        [int(track_ids[i]), int(first[i]), int(last[i])] for i in range(n_people)
    ]

    if cfg.max_people is not None:
        xy, conf = pad_people(xy, conf, cfg.max_people)
        padded = np.full(cfg.max_people, -1, np.int64)
        padded[: track_ids.size] = track_ids
        track_ids = padded

    meta: dict[str, Any] = {"track_report": report.as_dict(), "track_spans": spans}
    if extra_meta:
        meta.update(extra_meta)

    clip = Clip(
        xy=xy,
        conf=conf,
        t=np.asarray(times, np.float32),
        label=label,
        action=action,
        source=source,
        fps=fps,
        width=width,
        height=height,
        clip_id=clip_id,
        group_id=group_id or clip_id,
        track_ids=track_ids,
        n_people=n_people,
        meta=meta,
    )
    return VideoConversion(clip, report)


def convert_video(
    path: str | Path,
    *,
    label: int,
    action: str,
    source: str,
    tracker: PoseTracker,
    cfg: VideoConfig | None = None,
    clip_id: str | None = None,
    group_id: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> VideoConversion:
    """Run pose tracking over a video file and produce one Argus clip.

    Args:
        path: Video file.
        label: 0 non-violent, 1 violent.
        action: Fine-grained action name, e.g. "fight", "handshake".
        source: One of `VIDEO_SOURCES`.
        tracker: A `PoseTracker`; `YoloPoseTracker` in production. Its `reset` is
            called first so track ids do not bleed in from the previous video.
        cfg: Conversion settings.
        clip_id: Defaults to the file stem.
        group_id: Leakage group. Set this when several clips are cut from one
            source recording, otherwise near-duplicate windows land in different
            splits.
        extra_meta: Merged into the clip metadata.

    Returns:
        `VideoConversion(clip, report)`.

    Raises:
        OSError: If the video cannot be opened.
        ValueError: If the video yields no frames at all.
    """
    cfg = cfg or VideoConfig()
    path = Path(path)
    meta = probe_video(path)

    tracker.reset()
    per_frame: list[Sequence[Detection]] = []
    indices: list[int] = []
    raw_times: list[float] = []
    for info in iter_frames(path, stride=cfg.stride):
        per_frame.append(list(tracker(info.frame)))
        indices.append(info.index)
        raw_times.append(info.pos_s)
        if cfg.max_frames is not None and len(indices) >= cfg.max_frames:
            break

    if not indices:
        raise ValueError(f"{path.name}: decoded zero frames")

    src_fps = meta.fps if meta.fps > 0 else 0.0
    times, from_container = resolve_times(indices, raw_times, src_fps)
    fps = cfg.fps_override or (
        src_fps / cfg.stride if src_fps else 1.0 / max(_median_dt(times), 1e-6)
    )

    return assemble_clip(
        per_frame,
        times,
        label=label,
        action=action,
        source=source,
        fps=fps,
        width=meta.width,
        height=meta.height,
        clip_id=clip_id or path.stem,
        group_id=group_id or clip_id or path.stem,
        cfg=cfg,
        timestamps_from_container=from_container,
        extra_meta={
            "video_path": path.name,
            "container_fps": src_fps,
            "stride": cfg.stride,
            **(extra_meta or {}),
        },
    )


def _median_dt(times: Sequence[float]) -> float:
    """Median inter-frame interval, used only when the container has no fps."""
    if len(times) < 2:
        return 1.0
    return float(np.median(np.diff(np.asarray(times, np.float64))))


def label_from_directory(path: str | Path) -> tuple[str, int] | None:
    """Infer `(action, label)` from a RWF-2000 / RLVS style parent directory.

    Both datasets organise clips as ``<split>/<Fight|NonFight>/<clip>.avi``, and
    RLVS as ``Violence`` / ``NonViolence``. Matching is case- and
    separator-insensitive over every ancestor directory.

    Args:
        path: A video file path.

    Returns:
        ``(action, label)``, or None if no ancestor directory names a class.
    """
    for part in reversed(Path(path).parts[:-1]):
        key = part.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        for candidate, value in DIRECTORY_LABELS.items():
            if key == candidate.replace("-", "").replace("_", ""):
                return value
    return None


VIDEO_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".avi", ".mp4", ".mov", ".mkv", ".mpg", ".mpeg", ".webm", ".m4v"}
)


@dataclass(slots=True)
class VideoConvertSummary:
    """Counters from a directory conversion."""

    files_seen: int = 0
    files_converted: int = 0
    files_failed: int = 0
    files_no_people: int = 0
    by_action: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[str, str]] = field(default_factory=list)
    total_suspected_id_switches: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "files_seen": self.files_seen,
            "files_converted": self.files_converted,
            "files_failed": self.files_failed,
            "files_no_people": self.files_no_people,
            "by_action": dict(sorted(self.by_action.items())),
            "total_suspected_id_switches": self.total_suspected_id_switches,
            "failures": self.failures[:20],
        }


def convert_directory(
    src: str | Path,
    dst: str | Path,
    *,
    source: str,
    tracker: PoseTracker,
    cfg: VideoConfig | None = None,
    default_action: str | None = None,
    default_label: int | None = None,
    overwrite: bool = False,
    skip_empty: bool = True,
) -> VideoConvertSummary:
    """Convert every video under `src` into npz clips in `dst`.

    Args:
        src: Directory of videos, searched recursively.
        dst: Output directory.
        source: One of `VIDEO_SOURCES`.
        tracker: A `PoseTracker`.
        cfg: Conversion settings.
        default_action: Used when the directory layout does not name a class.
        default_label: Used when the directory layout does not name a class.
        overwrite: Re-convert clips whose npz already exists.
        skip_empty: Do not write clips where no track survived. These are
            counted in `files_no_people` rather than discarded silently.

    Returns:
        A `VideoConvertSummary`. Per-file failures are recorded, not raised.

    Raises:
        ValueError: If a file's class cannot be determined and no default was
            given -- guessing a violence label is never acceptable.
    """
    cfg = cfg or VideoConfig()
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    summary = VideoConvertSummary()

    for path in sorted(Path(src).rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            continue
        summary.files_seen += 1

        inferred = label_from_directory(path.relative_to(src))
        if inferred is None:
            if default_action is None or default_label is None:
                raise ValueError(
                    f"cannot determine a class for {path}: no Fight/NonFight-style "
                    "ancestor directory and no default_action/default_label given"
                )
            action, label = default_action, int(default_label)
        else:
            action, label = inferred

        out = dst / f"{path.stem}.npz"
        if out.exists() and not overwrite:
            continue

        try:
            clip, report = convert_video(
                path,
                label=label,
                action=action,
                source=source,
                tracker=tracker,
                cfg=cfg,
                clip_id=path.stem,
                group_id=path.stem,
            )
        except (OSError, ValueError) as exc:
            summary.files_failed += 1
            summary.failures.append((path.name, f"{type(exc).__name__}: {exc}"))
            log.exception("failed to convert %s", path)
            continue

        summary.total_suspected_id_switches += report.suspected_id_switches
        if clip.n_people == 0 and skip_empty:
            summary.files_no_people += 1
            log.warning("%s: no tracked people, not written", path.name)
            continue

        clip.save(out)
        summary.files_converted += 1
        summary.by_action[action] = summary.by_action.get(action, 0) + 1

    return summary


__all__ = [
    "DIRECTORY_LABELS",
    "Detection",
    "FrameInfo",
    "NUM_COCO_KP",
    "PoseTracker",
    "SWITCH_WINDOW_FRAMES",
    "TrackReport",
    "VIDEO_SOURCES",
    "VIDEO_SUFFIXES",
    "VideoConfig",
    "VideoConversion",
    "VideoConvertSummary",
    "VideoMeta",
    "YoloPoseTracker",
    "assemble_clip",
    "coco17_to_argus13",
    "convert_directory",
    "convert_video",
    "iter_frames",
    "label_from_directory",
    "probe_video",
    "resolve_times",
]
