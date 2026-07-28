"""Mocap extraction: the rest-pose artefact guard and action classification.

These do not require Blender -- they exercise the pure-numpy and pure-string
logic, which is where the bugs actually were.
"""

from __future__ import annotations

import numpy as np
import pytest

from argus.core.schema import KP, NUM_KP
from argus.data.mocap import ACTION_MAP, _drop_rest_pose, classify


def _walk(n: int = 40, step: float = 0.02) -> np.ndarray:
    """A benign trajectory: every joint drifting at a constant small rate."""
    xyz = np.zeros((n, NUM_KP, 3), np.float32)
    xyz[:, :, 0] = np.arange(n)[:, None] * step
    xyz[:, :, 1] = np.linspace(0, 1, NUM_KP)[None, :]
    return xyz


class TestRestPoseGuard:
    def test_drops_a_leading_bind_pose(self):
        """The real artefact: frame 0 at the origin, the clip metres away.

        Measured on the Rokoko pack, this produced a 6.4 torso-length step and
        an apparent 154 TL/s punch -- about 73 m/s.
        """
        xyz = _walk()
        xyz[0] = 0.0  # bind pose at world origin
        out, frames = _drop_rest_pose(xyz, list(range(len(xyz))))
        assert len(out) == len(xyz) - 1
        assert frames[0] == 1
        assert np.allclose(out[0], xyz[1])

    def test_keeps_clean_motion_untouched(self):
        xyz = _walk()
        out, frames = _drop_rest_pose(xyz, list(range(len(xyz))))
        assert len(out) == len(xyz)
        assert frames[0] == 0

    def test_keeps_a_genuinely_explosive_opening(self):
        """A fast first frame is not automatically an artefact.

        The guard must not silently eat the start of a clip that opens mid-strike
        -- that would delete exactly the onset we need.
        """
        xyz = _walk()
        xyz[1:, :, 0] += 0.06  # a real, if brisk, opening move
        out, _ = _drop_rest_pose(xyz, list(range(len(xyz))))
        assert len(out) == len(xyz)

    def test_short_clips_are_left_alone(self):
        xyz = _walk(n=3)
        out, frames = _drop_rest_pose(xyz, [0, 1, 2])
        assert len(out) == 3 and frames == [0, 1, 2]


class TestClassify:
    def test_longest_pattern_wins(self):
        """`boxing` is a substring of `ShadowBoxing`.

        Declaration-order matching labelled a strike-at-nothing clip as real
        violence, which would teach the model that punching air is an assault.
        """
        assert classify("ShadowBoxing_mixamo.fbx") == ("shadow_punch", 0)
        assert classify("Boxing_mixamo.fbx") == ("punch", 1)

    def test_underscored_patterns_match_stripped_names(self):
        assert classify("KnockOut_Winner_mixamo.fbx") == ("knock_over", 1)
        assert classify("KnockOut_Loser_mixamo.fbx") == ("knock_over_victim", 1)

    def test_unknown_defaults_to_negative(self):
        """An unrecognised clip must never default to violent."""
        action, label = classify("SomeRandomThing.fbx")
        assert action == "unknown" and label == 0

    @pytest.mark.parametrize("name,expect", [
        ("Waving.fbx", 0), ("Clapping.fbx", 0), ("HipHopDancing.fbx", 0),
        ("BigFrontKick_mixamo.fbx", 1), ("RoundHouseKick_mixamo.fbx", 1),
    ])
    def test_label_assignment(self, name, expect):
        assert classify(name)[1] == expect

    def test_weapon_actions_are_not_silently_positive(self):
        """A knife or sword is not in the skeleton.

        Labelling these violent would ask the model to separate `slash` from
        `reach` using information the features do not contain.
        """
        for n in ("SwordFight_mixamo.fbx", "KnifeFight_mixamo.fbx"):
            assert classify(n) == ("unknown", 0)
