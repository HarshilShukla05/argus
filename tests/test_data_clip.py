"""Tests for the unified clip format: invariants, padding, round-trip."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus.core.schema import NUM_KP, SCHEMA_VERSION  # noqa: E402
from argus.data.clip import (  # noqa: E402
    Clip,
    describe,
    harmonize,
    pad_people,
    stack_people,
)


def make_clip(t: int = 6, p: int = 2, **kw) -> Clip:
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (t, p, NUM_KP, 2)).astype(np.float32)
    conf = rng.uniform(0.4, 1.0, (t, p, NUM_KP)).astype(np.float32)
    kw.setdefault("label", 1)
    kw.setdefault("action", "punch")
    kw.setdefault("source", "ntu120")
    kw.setdefault("fps", 30.0)
    kw.setdefault("width", 1280)
    kw.setdefault("height", 720)
    kw.setdefault("clip_id", "unit_clip")
    return Clip(xy=xy, conf=conf, t=np.arange(t, dtype=np.float32) / 30.0, **kw)


# ---------------------------------------------------------------- invariants
def test_harmonize_makes_presence_iff_positive_conf():
    xy = np.array([[1.0, 2.0], [np.nan, 5.0], [7.0, 8.0], [9.0, 9.0]], np.float32)
    conf = np.array([0.9, 0.9, 0.0, 0.5], np.float32)

    out_xy, out_conf = harmonize(xy, conf)

    absent = np.isnan(out_xy).any(axis=-1)
    assert np.array_equal(absent, out_conf == 0.0)
    # a half-NaN coordinate is absent, and its confidence is zeroed
    assert np.isnan(out_xy[1]).all() and out_conf[1] == 0.0
    # zero confidence NaNs out the coordinate even though it was finite
    assert np.isnan(out_xy[2]).all()
    assert out_conf[0] == pytest.approx(0.9) and out_conf[3] == pytest.approx(0.5)


def test_harmonize_does_not_mutate_inputs():
    xy = np.array([[np.nan, 1.0]], np.float32)
    conf = np.array([0.7], np.float32)
    harmonize(xy, conf)
    assert conf[0] == pytest.approx(0.7)


def test_harmonize_rejects_misaligned_shapes():
    with pytest.raises(ValueError, match="not aligned"):
        harmonize(np.zeros((4, 2), np.float32), np.zeros((3,), np.float32))


def test_save_enforces_the_invariant_even_if_caller_did_not():
    clip = make_clip()
    clip.conf[0, 0, 3] = 0.0            # present coordinate, zero confidence
    clip.xy[1, 0, 4] = np.nan           # NaN coordinate, positive confidence

    path = clip.save(Path(pytest.importorskip("tempfile").mkdtemp()) / "c.npz")
    back = Clip.load(path)

    absent = np.isnan(back.xy).any(axis=-1)
    assert np.array_equal(absent, back.conf == 0.0)
    assert np.isnan(back.xy[0, 0, 3]).all()
    assert back.conf[1, 0, 4] == 0.0


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"label": 2}, "label must be 0 or 1"),
        ({"source": "kinetics"}, "source must be one of"),
        ({"action": ""}, "action must be a non-empty"),
        ({"fps": 0.0}, "fps must be positive"),
    ],
)
def test_clip_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_clip(**kwargs)


def test_clip_rejects_bad_shapes():
    with pytest.raises(ValueError, match=r"xy must be \(T, P, 13, 2\)"):
        Clip(
            xy=np.zeros((4, 2, 17, 2), np.float32),
            conf=np.zeros((4, 2, 17), np.float32),
            t=np.zeros(4, np.float32),
            label=0, action="hug", source="ntu120",
            fps=30.0, width=1, height=1, clip_id="x",
        )
    with pytest.raises(ValueError, match="t must be"):
        Clip(
            xy=np.zeros((4, 2, NUM_KP, 2), np.float32),
            conf=np.zeros((4, 2, NUM_KP), np.float32),
            t=np.zeros(3, np.float32),
            label=0, action="hug", source="ntu120",
            fps=30.0, width=1, height=1, clip_id="x",
        )


def test_group_id_defaults_to_clip_id_and_track_ids_default_to_range():
    clip = make_clip(p=3, clip_id="abc")
    assert clip.group_id == "abc"
    assert np.array_equal(clip.track_ids, [0, 1, 2])
    assert clip.n_people == 3


# ---------------------------------------------------------------- round trip
def test_npz_round_trip_preserves_everything(tmp_path):
    clip = make_clip(t=9, p=2, clip_id="rt", label=0, action="handshake")
    clip.group_id = "grp"
    clip.meta = {"view": {"elevation_deg": 30.0}, "n": 3}

    back = Clip.load(clip.save(tmp_path / "rt.npz"))

    np.testing.assert_allclose(back.xy, clip.xy, equal_nan=True)
    np.testing.assert_allclose(back.conf, clip.conf)
    np.testing.assert_allclose(back.t, clip.t)
    assert (back.label, back.action, back.source) == (0, "handshake", "ntu120")
    assert (back.fps, back.width, back.height) == (30.0, 1280, 720)
    assert (back.clip_id, back.group_id) == ("rt", "grp")
    assert back.n_people == 2
    assert back.meta == {"view": {"elevation_deg": 30.0}, "n": 3}
    assert back.schema_version == SCHEMA_VERSION


def test_load_rejects_a_future_schema_version(tmp_path):
    clip = make_clip()
    path = clip.save(tmp_path / "future.npz")
    with np.load(path) as z:
        payload = {k: z[k] for k in z.files}
    payload["schema_version"] = np.int64(SCHEMA_VERSION + 1)
    np.savez_compressed(path, **payload)

    with pytest.raises(ValueError, match="schema_version"):
        Clip.load(path)


def test_save_appends_the_npz_suffix(tmp_path):
    out = make_clip().save(tmp_path / "nosuffix")
    assert out.name == "nosuffix.npz" and out.exists()


# ------------------------------------------------------------------ padding
def test_pad_people_pads_with_absent_slots():
    xy = np.zeros((5, 1, NUM_KP, 2), np.float32)
    conf = np.ones((5, 1, NUM_KP), np.float32)

    xy2, conf2 = pad_people(xy, conf, 3)

    assert xy2.shape == (5, 3, NUM_KP, 2) and conf2.shape == (5, 3, NUM_KP)
    assert np.isnan(xy2[:, 1:]).all()
    assert (conf2[:, 1:] == 0).all()
    assert (conf2[:, 0] == 1).all()


def test_pad_people_truncates_keeping_the_most_visible_tracks():
    t = 10
    xy = np.zeros((t, 3, NUM_KP, 2), np.float32)
    conf = np.zeros((t, 3, NUM_KP), np.float32)
    conf[:2, 0] = 1.0        # slot 0 visible in 2 frames
    conf[:, 1] = 1.0         # slot 1 visible in all 10
    conf[:6, 2] = 1.0        # slot 2 visible in 6

    _, conf2 = pad_people(xy, conf, 2)

    visible = (conf2 > 0).any(-1).sum(0)
    assert sorted(visible.tolist()) == [6, 10]


def test_pad_people_is_a_no_op_at_the_exact_width():
    xy = np.zeros((4, 2, NUM_KP, 2), np.float32)
    conf = np.ones((4, 2, NUM_KP), np.float32)
    xy2, conf2 = pad_people(xy, conf, 2)
    assert xy2.shape == xy.shape and conf2.shape == conf.shape


def test_stack_people_round_trips_and_handles_the_empty_case():
    a_xy = np.zeros((4, NUM_KP, 2), np.float32)
    b_xy = np.ones((4, NUM_KP, 2), np.float32)
    conf = np.ones((4, NUM_KP), np.float32)

    xy, c = stack_people([a_xy, b_xy], [conf, conf])
    assert xy.shape == (4, 2, NUM_KP, 2) and c.shape == (4, 2, NUM_KP)
    assert (xy[:, 1] == 1).all()

    xy0, c0 = stack_people([], [])
    assert xy0.shape == (0, 0, NUM_KP, 2) and c0.shape == (0, 0, NUM_KP)

    with pytest.raises(ValueError, match="conf arrays"):
        stack_people([a_xy], [conf, conf])


# ----------------------------------------------------------------- reporting
def test_present_and_describe():
    clip = make_clip(t=5, p=2)
    clip.conf[3, 1] = 0.0
    clip.xy[3, 1] = np.nan

    present = clip.present()
    assert present.shape == (5, 2)
    assert not present[3, 1] and present[3, 0]

    d = describe(clip)
    assert d["clip_id"] == "unit_clip" and d["frames"] == 5 and d["slots"] == 2
    assert 0.0 < d["visible_frac"] <= 1.0
