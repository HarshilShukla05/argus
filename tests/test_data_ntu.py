"""End-to-end tests for the NTU RGB+D 120 converter.

Real NTU data cannot be redistributed, so every fixture here is written by
`argus.data.synth` into NTU's genuine `.skeleton` token layout and then parsed
back by the production parser.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus.core.schema import KP, NUM_KP  # noqa: E402
from argus.data import ntu, synth  # noqa: E402
from argus.data.clip import Clip  # noqa: E402
from argus.data.reproject import ViewSpec  # noqa: E402


# ------------------------------------------------------------ action taxonomy
def test_there_are_exactly_26_mutual_actions_in_the_two_published_blocks():
    """A050-A060 and A106-A120, which is the 26 the NTU-120 paper quotes."""
    assert len(ntu.NTU_MUTUAL_ACTIONS) == 26
    assert ntu.NTU_MUTUAL_ACTIONS == frozenset(range(50, 61)) | frozenset(range(106, 121))
    assert set(ntu.NTU_TO_ARGUS) == ntu.NTU_MUTUAL_ACTIONS


def test_the_action_table_covers_a001_to_a120_with_no_gaps():
    assert set(ntu.NTU_ACTION_LABELS) == set(range(1, 121))
    assert ntu.NTU_ACTION_LABELS[50] == "punching/slapping other person"
    assert ntu.NTU_ACTION_LABELS[112] == "high-five"
    assert ntu.NTU_ACTION_LABELS[120] == "finger-guessing game (playing rock-paper-scissors)"


@pytest.mark.parametrize(
    ("ntu_action", "action", "label"),
    [
        (50, "punch", 1),
        (51, "kick", 1),
        (52, "push", 1),
        (108, "knock_over", 1),
        (53, "pat_back", 0),
        (54, "point_finger", 0),
        (55, "hug", 0),
        (56, "give_object", 0),
        (58, "handshake", 0),
        (112, "high_five", 0),
    ],
)
def test_the_headline_positives_and_hard_negatives_map_as_intended(ntu_action, action, label):
    assert ntu.action_for(ntu_action) == ntu.ActionMapping(action, label)


def test_every_mutual_action_maps_to_a_unique_name_and_a_binary_label():
    names = [m.action for m in ntu.NTU_TO_ARGUS.values()]
    assert len(names) == len(set(names))
    assert {m.label for m in ntu.NTU_TO_ARGUS.values()} == {0, 1}


def test_single_person_actions_have_no_argus_mapping():
    with pytest.raises(KeyError, match="not a two-person mutual action"):
        ntu.action_for(43)          # A043 "falling", one person


def test_label_overrides_take_precedence():
    cfg = ntu.NtuConfig(label_overrides={109: 1})
    assert ntu.action_for(109).label == 0
    assert ntu.action_for(109, cfg) == ntu.ActionMapping("grab_stuff", 1)


def test_the_ambiguous_set_is_a_subset_of_the_mutual_actions():
    assert ntu.AMBIGUOUS_NTU_ACTIONS <= ntu.NTU_MUTUAL_ACTIONS


# ------------------------------------------------------------- joint mapping
def test_the_25_to_13_mapping_selects_the_right_named_joints():
    """Every Argus joint must come from the anatomically corresponding NTU joint."""
    expected = {
        KP.NOSE: "head",                 # the one approximation
        KP.L_SHOULDER: "l_shoulder", KP.R_SHOULDER: "r_shoulder",
        KP.L_ELBOW: "l_elbow", KP.R_ELBOW: "r_elbow",
        KP.L_WRIST: "l_wrist", KP.R_WRIST: "r_wrist",
        KP.L_HIP: "l_hip", KP.R_HIP: "r_hip",
        KP.L_KNEE: "l_knee", KP.R_KNEE: "r_knee",
        KP.L_ANKLE: "l_ankle", KP.R_ANKLE: "r_ankle",
    }
    assert len(ntu.NTU25_TO_ARGUS13) == NUM_KP
    for kp, name in expected.items():
        assert ntu.NTU25_JOINT_NAMES[ntu.NTU25_TO_ARGUS13[kp]] == name


def test_the_mapping_never_reuses_a_joint_and_stays_in_range():
    assert len(set(ntu.NTU25_TO_ARGUS13.tolist())) == NUM_KP
    assert ntu.NTU25_TO_ARGUS13.min() >= 0
    assert ntu.NTU25_TO_ARGUS13.max() < ntu.NUM_NTU_JOINTS


def test_the_25_joint_names_match_the_published_order():
    assert ntu.NUM_NTU_JOINTS == 25
    assert ntu.NTU25_JOINT_NAMES[0] == "spine_base"
    assert ntu.NTU25_JOINT_NAMES[3] == "head"
    # NTU calls joint 21 (1-indexed) "spine"; it is Kinect's SpineShoulder.
    assert ntu.NTU25_JOINT_NAMES[20] == "spine_shoulder"
    assert ntu.NTU25_JOINT_NAMES[24] == "r_thumb"


def test_ntu25_to_argus13_gathers_along_the_right_axis():
    marked = np.arange(25 * 3, dtype=np.float32).reshape(25, 3)
    picked = ntu.ntu25_to_argus13(marked)
    assert picked.shape == (NUM_KP, 3)
    np.testing.assert_allclose(picked[KP.L_WRIST], marked[6])       # l_wrist

    batched = np.broadcast_to(marked, (4, 2, 25, 3))
    assert ntu.ntu25_to_argus13(batched).shape == (4, 2, NUM_KP, 3)

    scalars = np.arange(25)
    assert ntu.ntu25_to_argus13(scalars).shape == (NUM_KP,)
    assert ntu.ntu25_to_argus13(np.zeros((4, 2, 25))).shape == (4, 2, NUM_KP)


def test_ntu25_to_argus13_rejects_a_wrong_joint_count():
    with pytest.raises(ValueError, match="25-joint axis"):
        ntu.ntu25_to_argus13(np.zeros((17, 3)))


def test_joint_mapping_notes_name_the_approximate_joint():
    assert "NOSE" in ntu.JOINT_MAPPING_NOTES
    assert "head" in ntu.JOINT_MAPPING_NOTES


# --------------------------------------------------------- coordinate frames
def test_kinect_to_world_is_its_own_inverse_and_preserves_handedness():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(20, 3)).astype(np.float32)
    np.testing.assert_allclose(ntu.kinect_to_world(ntu.kinect_to_world(pts)), pts, rtol=1e-6)

    # Two sign flips => determinant +1 => a mirrored skeleton is impossible.
    basis = ntu.kinect_to_world(np.eye(3, dtype=np.float32))
    assert np.linalg.det(basis) == pytest.approx(1.0)


def test_kinect_to_world_keeps_up_and_flips_the_two_lateral_axes():
    np.testing.assert_allclose(ntu.kinect_to_world(np.array([0, 1, 0], np.float32)), [0, 1, 0])
    np.testing.assert_allclose(ntu.kinect_to_world(np.array([1, 0, 0], np.float32)), [-1, 0, 0])
    np.testing.assert_allclose(ntu.kinect_to_world(np.array([0, 0, 1], np.float32)), [0, 0, -1])


def test_kinect_to_world_rejects_a_non_3d_trailing_axis():
    with pytest.raises(ValueError, match=r"expected \(\.\.\., 3\)"):
        ntu.kinect_to_world(np.zeros((4, 2)))


# ------------------------------------------------------------------ filenames
def test_parse_ntu_filename_accepts_ids_paths_and_extensions():
    for name in (
        "S001C002P003R002A013",
        "S001C002P003R002A013.skeleton",
        "/data/ntu/nturgb+d_skeletons/S001C002P003R002A013.skeleton",
    ):
        s = ntu.parse_ntu_filename(name)
        assert (s.setup, s.camera, s.subject, s.replication, s.action) == (1, 2, 3, 2, 13)
        assert s.name == "S001C002P003R002A013"


def test_group_id_collapses_the_three_simultaneous_cameras():
    """C001/C002/C003 are one performance filmed three times over -- one group."""
    ids = {
        ntu.parse_ntu_filename(f"S001C{c:03d}P003R002A050").group_id for c in (1, 2, 3)
    }
    assert len(ids) == 1
    other = ntu.parse_ntu_filename("S001C001P004R002A050").group_id
    assert other not in ids


@pytest.mark.parametrize("bad", ["nope", "S1C2P3R2A13", "S001C002P003R002", "S001C002P003R002A13"])
def test_parse_ntu_filename_rejects_malformed_ids(bad):
    with pytest.raises(ValueError, match="not an NTU sample id"):
        ntu.parse_ntu_filename(bad)


def test_load_missing_skeleton_list_ignores_the_prose_header(tmp_path):
    path = tmp_path / "missing.txt"
    path.write_text(
        "535 of the captured samples in the \"NTU RGB+D 120\" dataset have missing "
        "or incomplete skeleton data.\n"
        "If you are working on skeleton-based analysis, please ignore these files.\n"
        "\n"
        "S001C002P005R002A008\n"
        "S001C002P006R001A008\n",
        encoding="utf-8",
    )
    assert ntu.load_missing_skeleton_list(path) == {
        "S001C002P005R002A008", "S001C002P006R001A008"
    }


# ------------------------------------------------------------ skeleton parser
def test_parser_round_trips_a_file_written_in_the_native_format(tmp_path):
    spec = synth.SynthSpec(
        n_frames=12,
        people=(
            synth.PersonSpec(position=(-0.4, 0.0), facing_deg=90.0, action="punch"),
            synth.PersonSpec(position=(0.4, 0.0), facing_deg=-90.0),
        ),
        noise_m=0.0,
        seed=1,
    )
    world = synth.synth_skeletons_3d(spec)
    kinect = ntu.kinect_to_world(world) + np.array([0.0, 0.0, 3.0], np.float32)
    path = synth.write_ntu_skeleton_file(tmp_path / "S001C001P001R001A050.skeleton", kinect)

    seq = ntu.read_skeleton_file(path)

    assert seq.n_frames == 12 and seq.n_bodies == 2
    assert seq.xyz.shape == (12, 2, 25, 3)
    np.testing.assert_allclose(seq.xyz, kinect, atol=1e-6)
    assert (seq.tracking_state == 2).all()
    assert len(set(seq.body_ids.tolist())) == 2
    assert seq.color_xy.shape == (12, 2, 25, 2)
    assert np.isfinite(seq.color_xy).all()


def test_parser_represents_a_body_that_is_absent_for_part_of_the_clip(tmp_path):
    present = np.ones(16, bool)
    present[:5] = False          # second person walks in at frame 5
    spec = synth.SynthSpec(
        n_frames=16,
        people=(
            synth.PersonSpec(position=(-0.4, 0.0), facing_deg=90.0),
            synth.PersonSpec(position=(0.4, 0.0), facing_deg=-90.0, present=present),
        ),
        noise_m=0.0,
    )
    world = synth.synth_skeletons_3d(spec)
    kinect = ntu.kinect_to_world(world) + np.array([0.0, 0.0, 3.0], np.float32)
    path = synth.write_ntu_skeleton_file(tmp_path / "S001C001P001R001A059.skeleton", kinect)

    seq = ntu.read_skeleton_file(path)

    assert np.isnan(seq.xyz[:5, 1]).all()
    assert np.isfinite(seq.xyz[5:, 1]).all()
    assert (seq.tracking_state[:5, 1] == 0).all()
    # The absent body still holds slot 1, so identity is stable across the gap.
    assert seq.n_bodies == 2


def test_parser_preserves_per_joint_tracking_states(tmp_path):
    spec = synth.SynthSpec(
        n_frames=8,
        people=(synth.PersonSpec(),),
        noise_m=0.0,
        occlusion_rate=0.3,
        seed=4,
    )
    world = synth.synth_skeletons_3d(spec)
    state = synth.synth_tracking_state(spec, world)
    kinect = ntu.kinect_to_world(world) + np.array([0.0, 0.0, 3.0], np.float32)
    path = synth.write_ntu_skeleton_file(
        tmp_path / "S001C001P001R001A050.skeleton", kinect, tracking_state=state
    )

    seq = ntu.read_skeleton_file(path)
    np.testing.assert_array_equal(seq.tracking_state, state)
    assert set(np.unique(state).tolist()) >= {0, 1, 2}


def test_parser_raises_on_a_truncated_file(tmp_path):
    path = tmp_path / "S001C001P001R001A050.skeleton"
    path.write_text("3\n1\n1 0 1 0 1 0 0 0.0 0.0 2\n25\n1.0 2.0 3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truncated"):
        ntu.read_skeleton_file(path)


def test_parser_raises_on_a_wrong_joint_count(tmp_path):
    joints = "\n".join("0.1 0.2 0.3 1 1 1 1 1 0 0 0 2" for _ in range(20))
    path = tmp_path / "S001C001P001R001A050.skeleton"
    path.write_text(f"1\n1\n7 0 1 0 1 0 0 0.0 0.0 2\n20\n{joints}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="jointCount=20"):
        ntu.read_skeleton_file(path)


def test_parser_handles_a_zero_frame_file(tmp_path):
    path = tmp_path / "S001C001P001R001A050.skeleton"
    path.write_text("0\n", encoding="utf-8")
    seq = ntu.read_skeleton_file(path)
    assert seq.n_frames == 0 and seq.n_bodies == 0


def test_strict_mode_rejects_trailing_tokens(tmp_path):
    path = tmp_path / "S001C001P001R001A050.skeleton"
    path.write_text("1\n0\n999\n", encoding="utf-8")
    assert ntu.read_skeleton_file(path).n_frames == 1        # tolerated by default
    with pytest.raises(ValueError, match="unparsed tokens"):
        ntu.read_skeleton_file(path, strict=True)


# ------------------------------------------------------------- body selection
def _sequence_from(spec: synth.SynthSpec) -> ntu.NtuSkeletonSequence:
    world = synth.synth_skeletons_3d(spec)
    return ntu.NtuSkeletonSequence(
        xyz=ntu.kinect_to_world(world),
        color_xy=np.zeros(world.shape[:3] + (2,), np.float32),
        depth_xy=np.zeros(world.shape[:3] + (2,), np.float32),
        tracking_state=synth.synth_tracking_state(spec, world),
        body_ids=np.arange(world.shape[1], dtype=np.int64),
    )


def test_select_bodies_drops_a_single_frame_ghost():
    ghost = np.zeros(30, bool)
    ghost[7] = True
    spec = synth.SynthSpec(
        n_frames=30,
        people=(
            synth.PersonSpec(position=(-0.4, 0.0), action="punch"),
            synth.PersonSpec(position=(0.4, 0.0)),
            synth.PersonSpec(position=(3.0, 2.0), present=ghost),
        ),
        noise_m=0.0,
    )
    keep = ntu.select_bodies(_sequence_from(spec), max_bodies=2)
    assert keep.tolist() == [0, 1]


def test_select_bodies_prefers_the_movers_over_a_static_bystander():
    spec = synth.SynthSpec(
        n_frames=30,
        people=(
            synth.PersonSpec(position=(4.0, 3.0), action="idle"),      # static
            synth.PersonSpec(position=(-0.4, 0.0), action="punch"),
            synth.PersonSpec(position=(0.4, 0.0), action="push"),
        ),
        noise_m=0.0,
    )
    keep = ntu.select_bodies(_sequence_from(spec), max_bodies=2)
    assert keep.tolist() == [1, 2]


def test_select_bodies_returns_empty_rather_than_inventing_a_person():
    spec = synth.SynthSpec(n_frames=10, people=(), noise_m=0.0)
    assert ntu.select_bodies(_sequence_from(spec)).size == 0


def test_select_bodies_keeps_a_late_arrival():
    late = np.zeros(40, bool)
    late[20:] = True
    spec = synth.SynthSpec(
        n_frames=40,
        people=(
            synth.PersonSpec(position=(-0.4, 0.0), action="punch"),
            synth.PersonSpec(position=(0.4, 0.0), present=late),
        ),
        noise_m=0.0,
    )
    assert ntu.select_bodies(_sequence_from(spec), max_bodies=2).tolist() == [0, 1]


# ---------------------------------------------------------------- conversion
def test_convert_produces_one_valid_clip_per_synthetic_view(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=50)
    cfg = ntu.NtuConfig(n_views=4, width=1280, height=720, seed=3)

    clips = ntu.convert_skeleton_file(path, cfg)

    assert len(clips) == 4
    for k, clip in enumerate(clips):
        assert isinstance(clip, Clip)
        assert clip.source == "ntu120"
        assert (clip.action, clip.label) == ("punch", 1)
        assert clip.xy.shape == (40, 2, NUM_KP, 2)
        assert clip.conf.shape == (40, 2, NUM_KP)
        assert clip.n_people == 2
        assert clip.clip_id == f"S001C002P003R001A050_v{k:02d}"
        assert clip.group_id == "S001P003R001A050"
        assert clip.meta["view_index"] == k
        assert clip.meta["ntu_action"] == 50
        assert clip.meta["synthetic_view"] is True
        # presence invariant, and enough of the skeleton actually visible
        assert np.array_equal(np.isnan(clip.xy).any(-1), clip.conf == 0.0)
        assert (clip.conf > 0).mean() > 0.9


def test_all_views_share_a_group_id_so_they_cannot_straddle_a_split(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=58)
    clips = ntu.convert_skeleton_file(path, ntu.NtuConfig(n_views=5))
    assert len({c.group_id for c in clips}) == 1
    assert len({c.clip_id for c in clips}) == 5


def test_views_actually_differ_from_one_another(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=50)
    clips = ntu.convert_skeleton_file(path, ntu.NtuConfig(n_views=3, seed=9))
    a, b, c = (cl.xy for cl in clips)
    assert not np.allclose(a, b, equal_nan=True)
    assert not np.allclose(a, c, equal_nan=True)


def test_conversion_is_deterministic_for_a_given_seed(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=51)
    cfg = ntu.NtuConfig(n_views=3, seed=42)
    first = ntu.convert_skeleton_file(path, cfg)
    second = ntu.convert_skeleton_file(path, cfg)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(np.nan_to_num(a.xy, nan=-1), np.nan_to_num(b.xy, nan=-1))
        assert a.meta["view"] == b.meta["view"]


def test_different_samples_get_different_views_from_the_same_seed(tmp_path):
    cfg = ntu.NtuConfig(n_views=2, seed=42)
    a = ntu.convert_skeleton_file(synth.make_ntu_sample(tmp_path, action=50, subject=3), cfg)
    b = ntu.convert_skeleton_file(synth.make_ntu_sample(tmp_path, action=50, subject=4), cfg)
    assert a[0].meta["view"] != b[0].meta["view"]


def test_explicit_views_are_honoured_and_produce_cctv_geometry(tmp_path):
    """A high camera must compress the figure vertically relative to a level one."""
    path = synth.make_ntu_sample(tmp_path, action=50)
    cfg = ntu.NtuConfig(fit_to_frame=False, width=1280, height=720)
    views = [
        ViewSpec(0.0, 0.0, 0.0, 900.0),
        ViewSpec(60.0, 0.0, 0.0, 900.0),
    ]
    level, high = ntu.convert_skeleton_file(path, cfg, views=views)

    def vertical_extent(clip: Clip) -> float:
        v = clip.xy[..., 1]
        return float(np.nanmax(v) - np.nanmin(v))

    assert vertical_extent(high) < 0.7 * vertical_extent(level)


def test_conversion_respects_the_frame_size_when_fitting(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=55)
    cfg = ntu.NtuConfig(n_views=3, width=800, height=600, fit_to_frame=True)
    for clip in ntu.convert_skeleton_file(path, cfg):
        assert (clip.width, clip.height) == (800, 600)
        assert 0 <= np.nanmin(clip.xy[..., 0]) and np.nanmax(clip.xy[..., 0]) <= 800
        assert 0 <= np.nanmin(clip.xy[..., 1]) and np.nanmax(clip.xy[..., 1]) <= 600


def test_timestamps_are_seconds_at_the_configured_frame_rate(tmp_path):
    path = synth.make_ntu_sample(tmp_path, action=50)
    clip = ntu.convert_skeleton_file(path, ntu.NtuConfig(n_views=1, fps=30.0))[0]
    np.testing.assert_allclose(clip.t, np.arange(40) / 30.0, atol=1e-6)
    assert clip.fps == 30.0


def test_occluded_joints_become_absent_with_zero_confidence(tmp_path):
    spec = synth.SynthSpec(
        n_frames=20,
        people=(
            synth.PersonSpec(position=(-0.4, 0.0), facing_deg=90.0, action="punch"),
            synth.PersonSpec(position=(0.4, 0.0), facing_deg=-90.0),
        ),
        noise_m=0.0,
        occlusion_rate=0.25,
        seed=5,
    )
    path = synth.make_ntu_sample(tmp_path, action=50, spec=spec)
    clip = ntu.convert_skeleton_file(path, ntu.NtuConfig(n_views=1))[0]

    assert (clip.conf == 0.0).any()
    assert np.isnan(clip.xy[clip.conf == 0.0]).all()
    # Kinect's "Inferred" state maps to a distinct, lower confidence.
    assert set(np.unique(clip.conf).tolist()) <= {0.0, 0.5, 1.0}
    assert (clip.conf == 0.5).any()


def test_a_take_with_one_body_is_rejected_for_a_mutual_action(tmp_path):
    spec = synth.SynthSpec(n_frames=20, people=(synth.PersonSpec(action="punch"),), noise_m=0.0)
    path = synth.make_ntu_sample(tmp_path, action=50, spec=spec)
    assert ntu.convert_skeleton_file(path, ntu.NtuConfig(drop_single_person=True)) == []
    assert len(ntu.convert_skeleton_file(path, ntu.NtuConfig(n_views=2, drop_single_person=False))) == 2


def test_a_single_body_take_still_pads_the_person_axis(tmp_path):
    spec = synth.SynthSpec(n_frames=20, people=(synth.PersonSpec(action="punch"),), noise_m=0.0)
    path = synth.make_ntu_sample(tmp_path, action=50, spec=spec)
    clip = ntu.convert_skeleton_file(
        path, ntu.NtuConfig(n_views=1, drop_single_person=False, max_people=2)
    )[0]
    assert clip.xy.shape[1] == 2 and clip.n_people == 1
    assert np.isnan(clip.xy[:, 1]).all() and (clip.conf[:, 1] == 0).all()
    assert clip.track_ids[1] == -1


# ------------------------------------------------------------ directory sweep
def test_convert_directory_filters_writes_and_reports(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    synth.make_ntu_sample(src, action=50, subject=1)          # punch, mutual
    synth.make_ntu_sample(src, action=58, subject=2)          # handshake, mutual
    synth.make_ntu_sample(src, action=43, subject=3)          # falling, single-person
    (src / "notes.txt").write_text("ignore me", encoding="utf-8")

    summary = ntu.convert_directory(src, dst, ntu.NtuConfig(n_views=2, seed=1))

    assert summary.files_seen == 2            # A043 filtered out before conversion
    assert summary.files_converted == 2
    assert summary.clips_written == 4
    assert summary.by_action == {"handshake": 2, "punch": 2}
    assert len(list(dst.glob("*.npz"))) == 4
    for path in dst.glob("*.npz"):
        Clip.load(path)


def test_convert_directory_honours_the_missing_skeleton_list(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    synth.make_ntu_sample(src, action=50, subject=1)
    synth.make_ntu_sample(src, action=50, subject=2)
    missing = tmp_path / "missing.txt"
    missing.write_text("header line\nS001C002P001R001A050\n", encoding="utf-8")

    summary = ntu.convert_directory(
        src, dst, ntu.NtuConfig(n_views=1), missing_list=missing
    )
    assert summary.files_seen == 1
    assert {p.stem for p in dst.glob("*.npz")} == {"S001C002P002R001A050_v00"}


def test_convert_directory_records_a_corrupt_file_instead_of_dying(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    synth.make_ntu_sample(src, action=50, subject=1)
    (src / "S001C002P009R001A050.skeleton").write_text("5\n1\n", encoding="utf-8")

    summary = ntu.convert_directory(src, dst, ntu.NtuConfig(n_views=1))

    assert summary.files_converted == 1
    assert summary.files_failed == 1
    assert summary.failures[0][0] == "S001C002P009R001A050"
    assert "ValueError" in summary.failures[0][1]


def test_convert_directory_skips_existing_output_unless_overwritten(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    synth.make_ntu_sample(src, action=50)
    cfg = ntu.NtuConfig(n_views=1)

    assert ntu.convert_directory(src, dst, cfg).clips_written == 1
    assert ntu.convert_directory(src, dst, cfg).clips_written == 0
    assert ntu.convert_directory(src, dst, cfg, overwrite=True).clips_written == 1


def test_iter_skeleton_files_is_sorted_and_action_filtered(tmp_path):
    for subject, action in ((2, 50), (1, 58), (3, 43)):
        synth.make_ntu_sample(tmp_path, action=action, subject=subject)
    found = [s.name for _, s in ntu.iter_skeleton_files(tmp_path)]
    assert found == ["S001C002P001R001A058", "S001C002P002R001A050"]
