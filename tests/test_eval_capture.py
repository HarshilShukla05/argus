"""Tests for the non-interactive parts of argus.apps.capture.

The recording loop needs a camera and a window, so it is not tested here. What
*is* tested is everything that can silently corrupt the eval set without anyone
noticing: label resolution, the sidecar contract, and the timing metadata that
detection latency is computed from.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from argus.apps import capture as C
from argus.core.schema import SCHEMA_VERSION, TARGET_FPS


# --------------------------------------------------------------------------
# Label resolution
# --------------------------------------------------------------------------
def test_known_actions_resolve_to_the_expected_label():
    assert C.resolve_action("hug", None).label == "negative"
    assert C.resolve_action("handshake", None).label == "negative"
    assert C.resolve_action("high_five", None).label == "negative"
    assert C.resolve_action("staged_punch", None).label == "positive"


def test_unknown_action_without_a_label_is_refused():
    # A mislabelled clip silently corrupts every metric derived from it, so
    # there is deliberately no default label.
    with pytest.raises(ValueError, match="unknown action"):
        C.resolve_action("cartwheel", None)


def test_unknown_action_with_an_explicit_label_is_allowed():
    spec = C.resolve_action("cartwheel", "negative")
    assert spec.label == "negative"
    assert spec.wants_onset is False


def test_a_new_positive_action_wants_onset_marks():
    assert C.resolve_action("headbutt", "positive").wants_onset is True


def test_label_override_flips_onset_marking():
    # Recording hugs as positives would be a mistake, but if an operator
    # deliberately does it the spec must stay self-consistent.
    assert C.resolve_action("hug", "positive").wants_onset is True
    assert C.resolve_action("staged_punch", "negative").wants_onset is False


def test_bad_label_override_is_refused():
    with pytest.raises(ValueError, match="positive.*negative"):
        C.resolve_action("hug", "maybe")


def test_the_catalogue_covers_the_hard_negatives_that_define_the_product():
    # These are the actions named in the product requirement. If one of them
    # disappears from the catalogue, nobody will record clips of it.
    for required in ("hug", "handshake", "high_five", "dance", "jog", "wave"):
        assert required in C.ACTIONS, required
        assert C.ACTIONS[required].label == "negative"
    assert any(s.wants_onset for s in C.ACTIONS.values())


def test_every_catalogue_entry_is_well_formed():
    for name, spec in C.ACTIONS.items():
        assert spec.label in ("positive", "negative"), name
        assert spec.hint, name
        # Only positives can carry strike onsets; a negative has no strike.
        assert not (spec.wants_onset and spec.label == "negative"), name
        assert not (spec.label == "positive" and not spec.wants_onset), name


# --------------------------------------------------------------------------
# Sidecar contract
# --------------------------------------------------------------------------
def _record(onsets=(), n_frames=60, fps=15.0, label="positive"):
    rec = C.ClipRecord(
        clip_id="staged_punch_ab12cd_001",
        action="staged_punch",
        label=label,
        index=1,
        fps_requested=fps,
        width=1280,
        height=720,
        codec="mp4v",
        camera="0",
        video_filename="staged_punch_ab12cd_001.mp4",
        started_utc="2026-07-27T12:00:00Z",
    )
    rec.frame_timestamps_s = list(np.arange(n_frames) / fps)
    rec.strike_onsets_s = list(onsets)
    return rec


def test_sidecar_is_json_serialisable_and_carries_the_schema_version():
    sc = _record(onsets=[1.5]).to_sidecar(0.0)
    round_tripped = json.loads(json.dumps(sc))
    assert round_tripped["schema_version"] == SCHEMA_VERSION
    assert round_tripped["capture_version"] == C.CAPTURE_VERSION
    assert round_tripped["label"] == "positive"
    assert round_tripped["video"].endswith(".mp4")


def test_frame_timestamps_are_the_declared_timing_authority():
    # schema.Frame.t is seconds since stream start and is the only time source.
    # Deriving time from frame_index/fps breaks on a dropped frame, which is
    # the normal case on the RTSP streams this ships against.
    rec = _record(n_frames=60, fps=15.0)
    sc = rec.to_sidecar(0.0)
    assert sc["timing_authority"] == "frame_timestamps_s"
    assert sc["frame_timestamps_s"][0] == 0.0
    assert len(sc["frame_timestamps_s"]) == sc["n_frames"] == 60


def test_effective_fps_reflects_dropped_frames_not_the_request():
    # 30 frames delivered over the span of 60 -> the driver dropped half.
    rec = _record(n_frames=60, fps=15.0)
    rec.frame_timestamps_s = list(np.arange(30) / 7.5)
    sc = rec.to_sidecar(0.0)
    assert sc["fps_requested"] == 15.0
    assert sc["fps_effective"] == pytest.approx(7.5)


def test_short_clip_has_defined_duration_and_undefined_fps():
    rec = _record(n_frames=1)
    assert rec.duration_s == 0.0
    assert np.isnan(rec.fps_effective)


def test_positive_clip_without_onsets_is_flagged_not_silently_accepted():
    # Such a clip cannot contribute to the latency gate at all. The flag is how
    # a downstream loader knows to exclude it rather than treat onset=0.
    sc = _record(onsets=[]).to_sidecar(0.0)
    assert sc["onsets_missing"] is True
    assert sc["strike_onsets_s"] == []
    sc_ok = _record(onsets=[1.5]).to_sidecar(0.0)
    assert sc_ok["onsets_missing"] is False


def test_negative_clip_is_never_flagged_for_missing_onsets():
    sc = _record(onsets=[], label="negative").to_sidecar(0.0)
    assert sc["onsets_missing"] is False


def test_reaction_offset_is_applied_but_the_raw_marks_are_preserved():
    # Live keypresses trail the real strike by operator reaction time, which is
    # the same order as the 250ms latency target. The correction must be
    # reversible, so both series and the offset itself are written.
    sc = _record(onsets=[1.50, 2.80]).to_sidecar(0.25)
    assert sc["strike_onsets_raw_s"] == pytest.approx([1.50, 2.80])
    assert sc["strike_onsets_s"] == pytest.approx([1.25, 2.55])
    assert sc["onset_reaction_offset_s"] == 0.25
    # A large correction must not push an onset before the start of the clip.
    clamped = _record(onsets=[0.1]).to_sidecar(0.5)
    assert clamped["strike_onsets_s"] == [0.0]


def test_onsets_are_unverified_until_a_human_frame_steps_them():
    sc = _record(onsets=[1.5]).to_sidecar(0.0)
    assert sc["onset_source"] == "live_keypress"
    assert sc["onset_frame_verified"] is False


def test_multiple_onsets_are_all_kept():
    sc = _record(onsets=[1.0, 1.8, 3.2]).to_sidecar(0.0)
    assert len(sc["strike_onsets_s"]) == 3


# --------------------------------------------------------------------------
# Video I/O
# --------------------------------------------------------------------------
def test_fourcc_works_on_this_opencv_build():
    assert isinstance(C._fourcc("mp4v"), int)


def test_open_camera_reports_a_missing_source_clearly(tmp_path):
    with pytest.raises(RuntimeError, match="cannot open camera source"):
        C._open_camera(str(tmp_path / "nope.mp4"), 640, 480, 15.0)


def test_written_video_is_readable_back(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), C._fourcc("mp4v"), TARGET_FPS, (320, 240))
    assert writer.isOpened()
    for i in range(30):
        writer.write(np.full((240, 320, 3), i * 8 % 255, np.uint8))
    writer.release()

    cap = C._open_camera(str(path), 320, 240, TARGET_FPS)
    try:
        assert cap.read()[0] is True
    finally:
        cap.release()


def test_hud_and_countdown_render_without_crashing():
    spec = C.ACTIONS["staged_punch"]
    frame = np.zeros((480, 640, 3), np.uint8)
    for flash in (False, True):
        for onsets in ([], [0.8, 1.9]):
            C._draw_hud(
                frame, spec=spec, action="staged_punch", clip_index=2, total_clips=10,
                saved=1, elapsed=1.25, seconds=4.0, onsets=onsets,
                recording=True, flash=flash,
            )
    C._draw_hud(
        frame, spec=C.ACTIONS["hug"], action="hug", clip_index=1, total_clips=20,
        saved=0, elapsed=0.0, seconds=4.0, onsets=[], recording=False, flash=False,
    )
    for n in (3, 0):
        C._draw_countdown(frame, n, spec, "staged_punch", 1, 10)
    assert frame.shape == (480, 640, 3)


# --------------------------------------------------------------------------
# CLI validation
# --------------------------------------------------------------------------
def test_cli_rejects_an_unknown_action_before_touching_the_camera(capsys):
    assert C.main(["--action", "cartwheel"]) == 2
    assert "unknown action" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--action", "hug", "--clips", "0"],
        ["--action", "hug", "--seconds", "0"],
        ["--action", "hug", "--fps", "-1"],
        ["--action", "hug", "--countdown", "-1"],
    ],
)
def test_cli_rejects_nonsense_parameters(argv):
    with pytest.raises(SystemExit):
        C.main(argv)


def test_capture_does_not_import_model_or_pose_code():
    # The operator recording hard negatives should not need torch installed,
    # and capture must keep working while the model is being rewritten. Checked
    # against the actual import statements, not the prose.
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(C))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    roots = {name.split(".")[0] for name in imported}
    assert roots.isdisjoint({"torch", "ultralytics", "numpy", "scipy"}), roots
    # The only Argus dependency permitted is the schema contract itself.
    assert {n for n in imported if n.startswith("argus")} == {"argus.core.schema"}
    assert "cv2" in roots
