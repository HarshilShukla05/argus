"""Dataset acquisition and conversion for Argus.

Every public dataset we use arrives in its own format -- NTU RGB+D 120 as
25-joint 3D Kinect `.skeleton` text files, RWF-2000 and RLVS as RGB video, our
own staged footage as whatever the camera produced. This package turns all of
them into one on-disk representation (`argus.data.clip.Clip`, one `.npz` per
clip) so that nothing downstream has to know where a sample came from.

Modules
-------
`clip`      The unified npz format: arrays, invariants, read/write.
`ntu`       NTU RGB+D 120 mutual-action converter (3D skeletons).
`reproject` Synthetic pinhole camera, used to re-render NTU from CCTV angles.
`video`     RGB video converter: YOLO11-pose + ByteTrack -> the same npz.
`dataset`   Index, filter, split and summarise a directory of clips.
`synth`     Fixtures in each source's *native* format, for testing converters
            against datasets we are not licensed to redistribute.

See `ACQUISITION.md` in this directory for how to obtain the real corpora and
what their licences do and do not permit.
"""

from __future__ import annotations

from argus.data.clip import (
    LABEL_NONVIOLENT,
    LABEL_VIOLENT,
    SOURCES,
    Clip,
    harmonize,
    pad_people,
    stack_people,
)
from argus.data.dataset import ClipIndex, ClipMeta, GroupKey, assert_no_leakage
from argus.data.reproject import Camera, Projection, ViewSpec, reproject, sample_views

__all__ = [
    "Camera",
    "Clip",
    "ClipIndex",
    "ClipMeta",
    "GroupKey",
    "LABEL_NONVIOLENT",
    "LABEL_VIOLENT",
    "Projection",
    "SOURCES",
    "ViewSpec",
    "assert_no_leakage",
    "harmonize",
    "pad_people",
    "reproject",
    "sample_views",
    "stack_people",
]
