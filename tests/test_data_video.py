"""End-to-end tests for the RGB-video converter.

Fixtures are genuine encoded video files written by `argus.data.synth`, decoded
by the production frame reader. Pose comes from `ReplayPoseTracker` so that
assertions about the *track policy* -- slot assignment, people entering and
leaving, id switches, overflow -- are exact rather than hostage to what a
detector happens to do on a stick figure. One test does additionally run the
real YOLO11-pose checkpoint, to keep the ultralytics API surface honest.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus.core.schema import COCO17_TO_ARGUS13, KP, NUM_KP  # noqa: E402
from argus.data import synth, video  # noqa: E402
from argus.data.clip import Clip  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = REPO_ROOT / "yolo11n-pose.pt"


@pytest.fixture(scope="module")
def fixture_video(tmp_path_factory) -> synth.SynthVideo:
    """A 24-frame, two-person, 320x180 encoded clip plus its ground truth."""
    root = tmp_path_factory.mktemp("video")
    return synth.make_synth_video(
        root / "punch_000.mp4",
        synth.default_pair_spec("punch", n_frames=24),
        width=320,
        height=180,
    )


def _detections(xy: np.ndarray, conf: np.ndarray, ids) -> list[video.Detection]:
    return [
        video.Detection(int(i), xy[k].astype(np.float32), conf[k].astype(np.float32))
        for k, i in enumerate(ids)
    ]


# ------------------------------------------------------------- keypoint remap
def test_coco17_to_argus13_uses_the_schema_gather_index():
    xy = np.arange(17 * 2, dtype=np.float32).reshape(17, 2)
    conf = np.arange(17, dtype=np.float32)

    xy13, conf13 = video.coco17_to_argus13(xy, conf)

    assert xy13.shape == (NUM_KP, 2) and conf13.shape == (NUM_KP,)
    np.testing.assert_array_equal(xy13, xy[COCO17_TO_ARGUS13])
    np.testing.assert_array_equal(conf13, conf[COCO17_TO_ARGUS13])


def test_coco17_to_argus13_lands_the_right_anatomy_in_the_right_slot():
    """Named COCO joints must arrive at the matching `KP` index."""
    coco = {name: i for i, name in enumerate(synth.COCO17_NAMES)}
    xy = np.zeros((17, 2), np.float32)
    for name, i in coco.items():
        xy[i] = (i + 1, -(i + 1))
    xy13, _ = video.coco17_to_argus13(xy, np.ones(17, np.float32))

    for kp, coco_name in [
        (KP.NOSE, "nose"),
        (KP.L_SHOULDER, "l_shoulder"), (KP.R_SHOULDER, "r_shoulder"),
        (KP.L_ELBOW, "l_elbow"), (KP.R_ELBOW, "r_elbow"),
        (KP.L_WRIST, "l_wrist"), (KP.R_WRIST, "r_wrist"),
        (KP.L_HIP, "l_hip"), (KP.R_HIP, "r_hip"),
        (KP.L_KNEE, "l_knee"), (KP.R_KNEE, "r_knee"),
        (KP.L_ANKLE, "l_ankle"), (KP.R_ANKLE, "r_ankle"),
    ]:
        np.testing.assert_array_equal(xy13[kp], xy[coco[coco_name]])


def test_coco17_to_argus13_is_batched():
    xy = np.zeros((5, 3, 17, 2), np.float32)
    conf = np.zeros((5, 3, 17), np.float32)
    xy13, conf13 = video.coco17_to_argus13(xy, conf)
    assert xy13.shape == (5, 3, NUM_KP, 2) and conf13.shape == (5, 3, NUM_KP)


@pytest.mark.parametrize(
    ("xy", "conf"),
    [
        (np.zeros((13, 2), np.float32), np.zeros(13, np.float32)),
        (np.zeros((17, 3), np.float32), np.zeros(17, np.float32)),
    ],
)
def test_coco17_to_argus13_rejects_a_non_coco_topology(xy, conf):
    with pytest.raises(ValueError):
        video.coco17_to_argus13(xy, conf)


# ------------------------------------------------------------- decoding, time
def test_iter_frames_decodes_every_frame_with_the_right_size(fixture_video):
    frames = list(video.iter_frames(fixture_video.path))
    assert len(frames) == 24
    assert [f.index for f in frames] == list(range(24))
    assert frames[0].frame.shape == (180, 320, 3)


def test_iter_frames_stride_keeps_source_indices(fixture_video):
    frames = list(video.iter_frames(fixture_video.path, stride=3))
    assert [f.index for f in frames] == [0, 3, 6, 9, 12, 15, 18, 21]


def test_iter_frames_rejects_a_bad_stride_and_a_missing_file(tmp_path, fixture_video):
    with pytest.raises(ValueError, match="stride must be"):
        next(video.iter_frames(fixture_video.path, stride=0))
    with pytest.raises(OSError, match="cannot open video"):
        next(video.iter_frames(tmp_path / "nope.mp4"))


def test_probe_video_reports_the_container_geometry(fixture_video):
    meta = video.probe_video(fixture_video.path)
    assert (meta.width, meta.height) == (320, 180)
    assert meta.fps == pytest.approx(30.0)


def test_resolve_times_uses_the_container_clock_when_it_is_strictly_increasing():
    t, from_container = video.resolve_times([0, 1, 2], [10.0, 10.05, 10.1], 30.0)
    np.testing.assert_allclose(t, [0.0, 0.05, 0.1], atol=1e-6)
    assert from_container


@pytest.mark.parametrize(
    "raw",
    [
        [0.0, 0.0, 0.0333],                 # repeated timestamp: a zero dt downstream
        [0.0, np.nan, 0.0666],              # a missing presentation time
        [0.0, 0.0666, 0.0333],              # out of order
    ],
)
def test_resolve_times_falls_back_to_the_index_when_the_clock_is_unusable(raw):
    t, from_container = video.resolve_times([0, 1, 2], raw, 30.0)
    np.testing.assert_allclose(t, [0.0, 1 / 30, 2 / 30], atol=1e-6)
    assert not from_container


def test_resolve_times_survives_a_container_with_no_fps_at_all():
    t, from_container = video.resolve_times([0, 2, 4], [np.nan] * 3, 0.0)
    np.testing.assert_allclose(t, [0.0, 1.0, 2.0])
    assert not from_container


# --------------------------------------------------------------- track policy
def test_slots_are_ordered_by_first_appearance_then_id():
    n = 8
    xy = np.zeros((17, 2), np.float32)
    conf = np.ones(17, np.float32)
    per_frame = []
    for i in range(n):
        ids = [7] if i < 3 else [7, 2]          # id 2 appears later despite a lower id
        per_frame.append(_detections(np.stack([xy] * len(ids)), np.stack([conf] * len(ids)), ids))

    clip, report = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=0, action="fight", source="staged",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(min_track_frames=1),
    )
    assert clip.track_ids.tolist() == [7, 2]
    assert report.n_tracks_kept == 2


def test_a_person_entering_and_leaving_is_nan_outside_their_interval():
    n = 12
    xy = np.full((1, 17, 2), 5.0, np.float32)
    conf = np.ones((1, 17), np.float32)
    per_frame = []
    for i in range(n):
        ids = [1]
        if 4 <= i < 9:
            ids = [1, 2]
        per_frame.append(_detections(np.repeat(xy, len(ids), 0), np.repeat(conf, len(ids), 0), ids))

    clip, _ = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=1, action="fight", source="rlvs",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(min_track_frames=1),
    )
    present = clip.present()
    assert present[:, 0].all()
    np.testing.assert_array_equal(present[:, 1], [False] * 4 + [True] * 5 + [False] * 3)
    assert np.isnan(clip.xy[:4, 1]).all() and np.isnan(clip.xy[9:, 1]).all()
    assert (clip.conf[:4, 1] == 0).all()
    assert clip.meta["track_spans"] == [[1, 0, 11], [2, 4, 8]]


def test_short_tracks_are_dropped_and_counted():
    n = 20
    xy = np.zeros((1, 17, 2), np.float32)
    conf = np.ones((1, 17), np.float32)
    per_frame = []
    for i in range(n):
        ids = [1] + ([99] if i == 5 else [])
        per_frame.append(_detections(np.repeat(xy, len(ids), 0), np.repeat(conf, len(ids), 0), ids))

    clip, report = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=0, action="fight", source="staged",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(min_track_frames=3),
    )
    assert report.n_tracks_raw == 2
    assert report.n_tracks_dropped_short == 1
    assert clip.track_ids.tolist() == [1]


def test_an_id_switch_becomes_two_disjoint_slots_and_is_reported():
    """The documented contract: we surface the switch, we do not stitch it."""
    n = 20
    xy = np.zeros((1, 17, 2), np.float32)
    conf = np.ones((1, 17), np.float32)
    per_frame = []
    for i in range(n):
        ids = [1] if i < 10 else [42]
        per_frame.append(_detections(np.repeat(xy, len(ids), 0), np.repeat(conf, len(ids), 0), ids))

    clip, report = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=1, action="fight", source="rwf2000",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(min_track_frames=1),
    )
    assert report.suspected_id_switches == 1
    assert clip.track_ids.tolist() == [1, 42]
    assert not (clip.present()[:, 0] & clip.present()[:, 1]).any()
    assert clip.meta["track_report"]["suspected_id_switches"] == 1


def test_two_people_present_throughout_are_not_flagged_as_a_switch():
    n = 15
    xy = np.zeros((2, 17, 2), np.float32)
    conf = np.ones((2, 17), np.float32)
    per_frame = [_detections(xy, conf, [1, 2]) for _ in range(n)]

    _, report = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=1, action="fight", source="rwf2000",
        fps=30.0, width=100, height=100, clip_id="c",
    )
    assert report.suspected_id_switches == 0


def test_max_people_truncates_to_the_most_visible_tracks_and_pads():
    n = 20
    xy = np.zeros((1, 17, 2), np.float32)
    conf = np.ones((1, 17), np.float32)
    per_frame = []
    for i in range(n):
        ids = [1, 2] + ([3] if i < 6 else [])
        per_frame.append(_detections(np.repeat(xy, len(ids), 0), np.repeat(conf, len(ids), 0), ids))

    clip, report = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=1, action="fight", source="rwf2000",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(max_people=2, min_track_frames=1),
    )
    assert report.n_tracks_dropped_overflow == 1
    assert clip.xy.shape[1] == 2 and clip.n_people == 2
    assert clip.track_ids.tolist() == [1, 2]


def test_max_people_pads_when_there_are_too_few_tracks():
    n = 10
    per_frame = [
        _detections(np.zeros((1, 17, 2), np.float32), np.ones((1, 17), np.float32), [1])
        for _ in range(n)
    ]
    clip, _ = video.assemble_clip(
        per_frame, np.arange(n) / 30.0, label=0, action="fight", source="staged",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(max_people=3),
    )
    assert clip.xy.shape[1] == 3 and clip.n_people == 1
    assert np.isnan(clip.xy[:, 1:]).all()
    assert clip.track_ids.tolist() == [1, -1, -1]


def test_a_clip_with_no_detections_is_valid_and_empty_not_an_error():
    clip, report = video.assemble_clip(
        [[] for _ in range(6)], np.arange(6) / 30.0, label=0, action="fight",
        source="staged", fps=30.0, width=100, height=100, clip_id="c",
    )
    assert clip.n_people == 0 and clip.xy.shape == (6, 0, NUM_KP, 2)
    assert report.frames_with_no_detection == 6 and report.max_concurrent == 0


def test_min_keypoint_conf_marks_weak_keypoints_absent():
    conf = np.full((1, 17), 0.9, np.float32)
    conf[0, COCO17_TO_ARGUS13[KP.L_WRIST]] = 0.1
    per_frame = [
        _detections(np.zeros((1, 17, 2), np.float32), conf, [1]) for _ in range(6)
    ]
    clip, _ = video.assemble_clip(
        per_frame, np.arange(6) / 30.0, label=0, action="fight", source="staged",
        fps=30.0, width=100, height=100, clip_id="c",
        cfg=video.VideoConfig(min_keypoint_conf=0.3),
    )
    assert (clip.conf[:, 0, KP.L_WRIST] == 0).all()
    assert np.isnan(clip.xy[:, 0, KP.L_WRIST]).all()
    assert (clip.conf[:, 0, KP.R_WRIST] > 0).all()


def test_assemble_clip_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="timestamps"):
        video.assemble_clip([[], []], [0.0], label=0, action="a", source="staged",
                            fps=30.0, width=1, height=1, clip_id="c")
    with pytest.raises(ValueError, match="source must be one of"):
        video.assemble_clip([[]], [0.0], label=0, action="a", source="ntu120",
                            fps=30.0, width=1, height=1, clip_id="c")


# ------------------------------------------------------------------ full path
def test_convert_video_reproduces_the_ground_truth_pixels(fixture_video):
    tracker = synth.ReplayPoseTracker(
        fixture_video.xy, fixture_video.conf, fixture_video.track_ids
    )
    clip, report = video.convert_video(
        fixture_video.path, label=1, action="fight", source="rwf2000", tracker=tracker
    )

    assert clip.xy.shape == (24, 2, NUM_KP, 2)
    assert (clip.width, clip.height) == (320, 180)
    assert clip.fps == pytest.approx(30.0)
    assert report.n_frames == 24 and report.n_tracks_kept == 2
    np.testing.assert_allclose(
        clip.xy, fixture_video.xy[:, :, COCO17_TO_ARGUS13], rtol=1e-5, equal_nan=True
    )
    np.testing.assert_allclose(clip.t, np.arange(24) / 30.0, atol=1e-4)
    assert report.timestamps_from_container


def test_convert_video_stride_halves_the_frame_rate(fixture_video):
    tracker = synth.ReplayPoseTracker(
        fixture_video.xy, fixture_video.conf, fixture_video.track_ids
    )
    clip, _ = video.convert_video(
        fixture_video.path, label=1, action="fight", source="rwf2000",
        tracker=tracker, cfg=video.VideoConfig(stride=2),
    )
    assert clip.n_frames == 12
    assert clip.fps == pytest.approx(15.0)
    np.testing.assert_allclose(clip.t, np.arange(12) * (2 / 30.0), atol=1e-4)


def test_convert_video_resets_the_tracker_before_starting(fixture_video):
    tracker = synth.ReplayPoseTracker(
        fixture_video.xy, fixture_video.conf, fixture_video.track_ids
    )
    a, _ = video.convert_video(fixture_video.path, label=1, action="fight",
                               source="rwf2000", tracker=tracker)
    b, _ = video.convert_video(fixture_video.path, label=1, action="fight",
                               source="rwf2000", tracker=tracker)
    np.testing.assert_allclose(a.xy, b.xy, equal_nan=True)


def test_convert_video_handles_a_person_walking_in_mid_clip(tmp_path):
    present = np.ones(24, bool)
    present[:10] = False
    spec = synth.SynthSpec(
        n_frames=24,
        people=(
            synth.PersonSpec(position=(-0.5, 0.0), facing_deg=90.0, action="punch"),
            synth.PersonSpec(position=(0.5, 0.0), facing_deg=-90.0, present=present),
        ),
        noise_m=0.0,
    )
    sv = synth.make_synth_video(tmp_path / "late.mp4", spec, width=320, height=180)
    tracker = synth.ReplayPoseTracker(sv.xy, sv.conf, sv.track_ids)

    clip, report = video.convert_video(
        sv.path, label=1, action="fight", source="staged", tracker=tracker
    )

    present_out = clip.present()
    assert present_out[:, 0].all()
    assert not present_out[:10, 1].any()
    assert present_out[10:, 1].all()
    assert report.max_concurrent == 2


def test_convert_video_survives_frames_where_the_tracker_finds_nobody(fixture_video):
    tracker = synth.ReplayPoseTracker(
        fixture_video.xy, fixture_video.conf, fixture_video.track_ids,
        drop_frames=frozenset({5, 6, 7}),
    )
    clip, report = video.convert_video(
        fixture_video.path, label=1, action="fight", source="rwf2000", tracker=tracker
    )
    assert report.frames_with_no_detection == 3
    assert not clip.present()[5:8].any()
    assert clip.n_frames == 24


def test_convert_video_raises_on_an_unopenable_file(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    tracker = synth.ReplayPoseTracker(
        np.zeros((1, 1, 17, 2), np.float32), np.zeros((1, 1, 17), np.float32),
        np.array([1]),
    )
    with pytest.raises(OSError):
        video.convert_video(bad, label=0, action="fight", source="staged", tracker=tracker)


# ----------------------------------------------------------- directory layout
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("train/Fight/x.avi", ("fight", 1)),
        ("val/NonFight/x.avi", ("non_fight", 0)),
        ("RLVS/Violence/v_1.mp4", ("fight", 1)),
        ("RLVS/NonViolence/nv_1.mp4", ("non_fight", 0)),
        ("data/non-violence/x.mp4", ("non_fight", 0)),
        ("data/Non_Violent/x.mp4", ("non_fight", 0)),
        ("data/misc/x.mp4", None),
    ],
)
def test_label_from_directory_covers_both_datasets_layouts(path, expected):
    assert video.label_from_directory(path) == expected


def test_label_from_directory_prefers_the_nearest_ancestor():
    assert video.label_from_directory("Fight/NonFight/x.avi") == ("non_fight", 0)


def test_convert_directory_walks_labels_and_writes(tmp_path):
    src, dst = tmp_path / "rwf", tmp_path / "out"
    made = synth.make_video_dataset(src, n_per_class=2, n_frames=16, width=320, height=180)
    lookup = {v.path.name: v for vids in made.values() for v in vids}

    class Replay:
        """One `ReplayPoseTracker` per file, chosen by the frame it is given."""

        def __init__(self) -> None:
            self.inner: synth.ReplayPoseTracker | None = None
            self.order = [lookup[k] for k in sorted(lookup)]
            self.i = -1

        def reset(self) -> None:
            self.i += 1
            sv = self.order[self.i]
            self.inner = synth.ReplayPoseTracker(sv.xy, sv.conf, sv.track_ids)

        def __call__(self, frame):
            assert self.inner is not None
            return self.inner(frame)

    summary = video.convert_directory(src, dst, source="rwf2000", tracker=Replay())

    assert summary.files_seen == 4 and summary.files_converted == 4
    assert summary.by_action == {"fight": 2, "non_fight": 2}
    written = sorted(p.stem for p in dst.glob("*.npz"))
    assert written == ["fight_000", "fight_001", "nonfight_000", "nonfight_001"]
    clip = Clip.load(dst / "fight_000.npz")
    assert clip.source == "rwf2000" and clip.label == 1 and clip.n_people == 2
    assert clip.group_id == "fight_000"


def test_convert_directory_refuses_to_guess_a_violence_label(tmp_path):
    src = tmp_path / "unlabelled"
    synth.make_synth_video(src / "misc" / "a.mp4", synth.default_pair_spec(n_frames=6),
                           width=160, height=90)

    class Null:
        def reset(self) -> None: ...
        def __call__(self, frame): return []

    with pytest.raises(ValueError, match="cannot determine a class"):
        video.convert_directory(src, tmp_path / "out", source="staged", tracker=Null())


def test_convert_directory_counts_but_does_not_write_empty_clips(tmp_path):
    src = tmp_path / "rwf"
    synth.make_video_dataset(src, n_per_class=1, n_frames=8, width=160, height=90)

    class Null:
        def reset(self) -> None: ...
        def __call__(self, frame): return []

    summary = video.convert_directory(src, tmp_path / "out", source="rwf2000", tracker=Null())
    assert summary.files_seen == 2
    assert summary.files_no_people == 2
    assert summary.files_converted == 0
    assert not list((tmp_path / "out").glob("*.npz"))


# ---------------------------------------------------------------- real model
@pytest.mark.skipif(not YOLO_WEIGHTS.exists(), reason="yolo11n-pose.pt not present")
def test_the_real_yolo_pose_tracker_runs_and_produces_a_valid_clip(fixture_video, tmp_path):
    """Keeps the ultralytics 8.4 API surface honest.

    A synthetic stick figure is not a person, so no assertion is made about how
    many people are detected -- only that `model.track(persist=True)` runs, that
    whatever it returns has COCO-17 topology, and that the result is a schema-
    valid clip that round-trips through the npz.
    """
    tracker = video.YoloPoseTracker(weights=YOLO_WEIGHTS, imgsz=320)
    clip, report = video.convert_video(
        fixture_video.path, label=1, action="fight", source="staged",
        tracker=tracker, cfg=video.VideoConfig(min_track_frames=1),
    )

    assert clip.n_frames == 24
    assert clip.xy.shape[2:] == (NUM_KP, 2)
    assert report.n_tracks_kept == clip.n_people
    assert np.array_equal(np.isnan(clip.xy).any(-1), clip.conf == 0.0)
    Clip.load(clip.save(tmp_path / "real.npz"))
