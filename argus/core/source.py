"""Frame sources.

Everything the engine sees arrives through `FrameSource`. Webcam today, RTSP on
a real site, video files in eval -- the engine cannot tell them apart, which is
the point: the deployment target must never leak into the detection logic.

The `t` a source emits is authoritative. For live sources it is wall-clock
arrival time; for files it is derived from the container timestamps. Downstream
velocity is always computed from `t`, never from frame index, because real
streams drop frames and an index-based derivative silently reports a punch as a
slow reach when that happens.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass(slots=True)
class RawFrame:
    index: int
    t: float
    bgr: np.ndarray


class FrameSource(Protocol):
    """Yields frames until the stream ends."""

    def __iter__(self) -> Iterator[RawFrame]: ...

    @property
    def fps(self) -> float: ...

    def close(self) -> None: ...


class VideoFileSource:
    """Decodes a video file at its native timestamps.

    Used for eval and dataset conversion. Unlike the live sources this never
    drops frames -- reproducibility matters more than realtime here.
    """

    def __init__(self, path: str, stride: int = 1) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self._stride = max(1, stride)
        self.path = path

    @property
    def fps(self) -> float:
        return self._fps / self._stride

    def __iter__(self) -> Iterator[RawFrame]:
        emitted = 0
        raw_index = 0
        while True:
            ok, bgr = self._cap.read()
            if not ok:
                break
            if raw_index % self._stride == 0:
                # Container position is more trustworthy than index/fps once a
                # file has variable frame rate, which plenty of CCTV exports do.
                pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                t = pos_ms / 1000.0 if pos_ms > 0 else raw_index / self._fps
                yield RawFrame(index=emitted, t=t, bgr=bgr)
                emitted += 1
            raw_index += 1

    def close(self) -> None:
        self._cap.release()


class LiveSource:
    """Webcam or RTSP, decimated to a target rate.

    Live capture is decimated by *dropping to the newest frame*, not by
    buffering. If inference falls behind, we want the current world state, not a
    queue of stale frames -- a late alert about a punch that already landed is
    worth nothing.
    """

    def __init__(
        self,
        uri: int | str = 0,
        target_fps: float = 15.0,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        self._cap = cv2.VideoCapture(uri)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open capture source: {uri!r}")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # A 1-frame driver buffer keeps latency near the sensor's own floor.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._target_fps = target_fps
        self._min_dt = 1.0 / target_fps
        self.uri = uri

    @property
    def fps(self) -> float:
        return self._target_fps

    def __iter__(self) -> Iterator[RawFrame]:
        index = 0
        t0 = time.monotonic()
        next_due = t0
        while True:
            ok, bgr = self._cap.read()
            if not ok:
                break
            now = time.monotonic()
            if now < next_due:
                continue  # decimate: discard, do not queue
            next_due = max(now, next_due + self._min_dt)
            yield RawFrame(index=index, t=now - t0, bgr=bgr)
            index += 1

    def close(self) -> None:
        self._cap.release()


class ArraySource:
    """Replays an in-memory list of frames. Test fixture."""

    def __init__(self, frames: list[np.ndarray], fps: float = 15.0) -> None:
        self._frames = frames
        self._fps = fps

    @property
    def fps(self) -> float:
        return self._fps

    def __iter__(self) -> Iterator[RawFrame]:
        for i, bgr in enumerate(self._frames):
            yield RawFrame(index=i, t=i / self._fps, bgr=bgr)

    def close(self) -> None:
        pass
