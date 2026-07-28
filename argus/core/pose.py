"""Multi-person pose estimation with persistent identity.

Two things distinguish this from the usual pose demo:

1. **Every** person is returned, not just the highest-confidence one. Violence
   is a relation between bodies; a single skeleton cannot express it.
2. Identities persist across frames via ByteTrack. Without stable IDs there is
   no such thing as "this pair of people over the last 1.6 seconds", and the
   entire dyad model is impossible.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from argus.core.schema import COCO17_TO_ARGUS13, MIN_KP_CONF, NUM_KP, Frame, Person


class PoseBackend(Protocol):
    """Turns a BGR image into a `Frame` of tracked people."""

    def infer(self, bgr: np.ndarray, index: int, t: float) -> Frame: ...

    def reset(self) -> None:
        """Clear tracker state. Call between independent clips."""


def _pick_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloPose:
    """YOLO11-pose + ByteTrack.

    Args:
        weights: Path to a `*-pose.pt` checkpoint.
        conf: Person-detection confidence floor. Deliberately lower than a
            typical demo's 0.5 -- a partially occluded attacker in a scuffle is
            exactly the detection we cannot afford to drop, and downstream
            per-keypoint confidence gating handles the resulting noise better
            than throwing the whole person away here.
        imgsz: Inference resolution.
        min_kp_conf: Keypoints below this become NaN rather than being trusted.
            An unreliable wrist coordinate is worse than a missing one: it
            fabricates velocity.
    """

    def __init__(
        self,
        weights: str = "yolo11n-pose.pt",
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
        min_kp_conf: float = MIN_KP_CONF,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        from ultralytics import YOLO

        self.device = _pick_device(device)
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.min_kp_conf = min_kp_conf
        self.tracker = tracker

    def infer(self, bgr: np.ndarray, index: int, t: float) -> Frame:
        results = self.model.track(
            bgr,
            persist=True,
            tracker=self.tracker,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            classes=[0],  # person
            verbose=False,
        )
        r = results[0]
        h, w = bgr.shape[:2]
        frame = Frame(index=index, t=t, people=[], width=w, height=h)

        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return frame

        xy_all = r.keypoints.xy.cpu().numpy()          # (N, 17, 2)
        conf_all = (
            r.keypoints.conf.cpu().numpy()
            if r.keypoints.conf is not None
            else np.ones(xy_all.shape[:2], dtype=np.float32)
        )
        boxes = r.boxes.xyxy.cpu().numpy()

        # Untracked detections get negative synthetic ids so they stay
        # distinguishable but can never collide with real track ids.
        if r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(np.int64)
        else:
            ids = -np.arange(1, len(boxes) + 1, dtype=np.int64)

        for i in range(len(boxes)):
            xy = xy_all[i][COCO17_TO_ARGUS13].astype(np.float32)
            kconf = conf_all[i][COCO17_TO_ARGUS13].astype(np.float32)
            xy[kconf < self.min_kp_conf] = np.nan

            if not _is_usable(xy):
                continue

            frame.people.append(
                Person(
                    track_id=int(ids[i]),
                    xy=xy,
                    conf=kconf,
                    bbox=tuple(float(v) for v in boxes[i]),  # type: ignore[arg-type]
                )
            )
        return frame

    def reset(self) -> None:
        # Ultralytics keeps tracker state on the predictor; dropping it forces a
        # fresh tracker on the next call so ids never bleed between clips.
        if getattr(self.model, "predictor", None) is not None:
            self.model.predictor.trackers = None
            self.model.predictor = None


def _is_usable(xy: np.ndarray) -> bool:
    """A person is usable only if we can establish their scale.

    Torso length is the unit every downstream feature is measured in. Without
    both hips and both shoulders there is no reliable scale, and admitting the
    person anyway would silently poison every distance in the dyad.
    """
    from argus.core.schema import HIPS, SHOULDERS

    torso_pts = [*HIPS, *SHOULDERS]
    return bool(np.isfinite(xy[torso_pts]).all())


def impute_missing(xy: np.ndarray, last_good: np.ndarray | None) -> np.ndarray:
    """Fill NaN keypoints from the previous frame, held at most one frame.

    Occlusion in a crowd is constant and brief. Carrying a stale coordinate
    forward indefinitely would invent motionless limbs, so callers are expected
    to age these out; this only bridges single-frame dropouts.
    """
    if last_good is None:
        return xy
    out = xy.copy()
    missing = ~np.isfinite(out)
    out[missing] = last_good[missing]
    return out


__all__ = ["PoseBackend", "YoloPose", "impute_missing", "NUM_KP"]
