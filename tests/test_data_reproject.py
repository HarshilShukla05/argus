"""Geometric tests for the synthetic camera.

These assert closed-form results, not "it produced numbers". A reprojection bug
would silently teach the model the wrong pose distribution, and nothing
downstream would catch it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus.data.reproject import (  # noqa: E402
    MAX_ABS_ELEVATION_DEG,
    auto_radius,
    fit_projection_to_frame,
    orbit_camera,
    project_with_camera,
    reproject,
    sample_views,
)

IMG = (1280, 720)
CX, CY = IMG[0] / 2, IMG[1] / 2


# ------------------------------------------------------- closed-form geometry
@pytest.mark.parametrize("elevation", [-40.0, 0.0, 15.0, 30.0, 60.0])
@pytest.mark.parametrize("azimuth", [-90.0, -45.0, 0.0, 45.0, 137.0])
def test_the_look_at_point_lands_on_the_principal_point(elevation, azimuth):
    """The point the camera aims at must project to the principal point, at any pose.

    This is the one identity that holds for every (elevation, azimuth) and so
    pins down the whole camera-basis construction.
    """
    centre = np.array([1.5, 0.8, -2.0])
    proj = reproject(
        centre[None, :], elevation, azimuth, 900.0,
        centre=centre, radius=5.0, image_size=IMG,
    )
    np.testing.assert_allclose(proj.uv[0], [CX, CY], atol=1e-3)
    assert proj.depth[0] == pytest.approx(5.0, rel=1e-5)


def test_frontal_view_has_the_textbook_pinhole_scale():
    """At az=el=0 a point h above centre lands f*h/r pixels above the centre."""
    f, r, h = 800.0, 4.0, 0.5
    pts = np.array([[0.0, 0.0, 0.0], [0.0, h, 0.0], [0.25, 0.0, 0.0]])
    proj = reproject(pts, 0.0, 0.0, f, centre=np.zeros(3), radius=r, image_size=IMG)

    np.testing.assert_allclose(proj.uv[0], [CX, CY], atol=1e-4)
    # +Y in world is up, and v grows downward, so the point is *above* centre.
    np.testing.assert_allclose(proj.uv[1], [CX, CY - f * h / r], atol=1e-4)
    # +X in world is image-right at azimuth 0.
    np.testing.assert_allclose(proj.uv[2], [CX + f * 0.25 / r, CY], atol=1e-4)


def test_azimuth_90_puts_the_camera_on_the_world_x_axis():
    """At az=+90 the camera sits on +X, so world +Z maps to image *left*."""
    f, r, d = 800.0, 4.0, 0.3
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, d]])
    proj, cam = reproject(
        pts, 0.0, 90.0, f, centre=np.zeros(3), radius=r, image_size=IMG,
        return_camera=True,
    )
    np.testing.assert_allclose(cam.position, [r, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(proj.uv[1], [CX - f * d / r, CY], atol=1e-4)


def test_elevation_flattens_a_standing_figure():
    """Raising the camera compresses vertical extent -- the CCTV foreshortening.

    A 1.7 m vertical pole spans progressively fewer pixels as the camera climbs,
    reaching zero at nadir. This is precisely the effect NTU's ~0-elevation
    cameras never produce and that we are synthesising to cover.
    """
    pole = np.array([[0.0, y, 0.0] for y in np.linspace(0.0, 1.7, 8)])
    centre = pole.mean(axis=0)

    spans = []
    for el in (0.0, 20.0, 40.0, 60.0, 80.0):
        uv = reproject(pole, el, 0.0, 900.0, centre=centre, radius=8.0, image_size=IMG).uv
        spans.append(uv[:, 1].max() - uv[:, 1].min())

    assert all(a > b for a, b in zip(spans, spans[1:]))
    assert spans[-1] < 0.25 * spans[0]


def test_elevation_separates_points_that_differ_only_in_depth():
    """At el=0 two points at camera height share a row; raising the camera splits them."""
    pts = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    centre = np.zeros(3)

    flat = reproject(pts, 0.0, 0.0, 900.0, centre=centre, radius=6.0, image_size=IMG).uv
    assert flat[0, 1] == pytest.approx(flat[1, 1], abs=1e-4)

    tilted = reproject(pts, 35.0, 0.0, 900.0, centre=centre, radius=6.0, image_size=IMG).uv
    assert abs(tilted[0, 1] - tilted[1, 1]) > 50.0


def test_roll_rotates_the_image_plane_by_the_stated_angle():
    f, r, h = 900.0, 5.0, 0.4
    pt = np.array([[0.0, h, 0.0]])
    upright = reproject(pt, 0.0, 0.0, f, centre=np.zeros(3), radius=r, image_size=IMG).uv[0]
    rolled = reproject(
        pt, 0.0, 0.0, f, centre=np.zeros(3), radius=r, image_size=IMG, roll_deg=90.0
    ).uv[0]

    du, dv = upright - [CX, CY], rolled - [CX, CY]
    assert np.linalg.norm(du) == pytest.approx(np.linalg.norm(dv), rel=1e-5)
    angle = math.degrees(math.atan2(dv[1], dv[0]) - math.atan2(du[1], du[0])) % 360.0
    assert angle == pytest.approx(90.0, abs=1e-3) or angle == pytest.approx(270.0, abs=1e-3)


# ------------------------------------------------------------- edge behaviour
def test_points_behind_the_camera_become_nan():
    centre = np.zeros(3)
    behind = np.array([[0.0, 0.0, 20.0]])       # far side of the pinhole at radius 5
    proj = reproject(behind, 0.0, 0.0, 900.0, centre=centre, radius=5.0, image_size=IMG)
    assert np.isnan(proj.uv).all() and np.isnan(proj.depth).all()


def test_nan_input_propagates_without_contaminating_neighbours():
    pts = np.array([[0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 0.3, 0.0]])
    proj = reproject(pts, 20.0, 10.0, 900.0, centre=np.zeros(3), radius=5.0, image_size=IMG)
    assert np.isnan(proj.uv[1]).all()
    assert np.isfinite(proj.uv[[0, 2]]).all()


def test_elevation_is_clamped_rather_than_going_singular():
    pt = np.array([[0.0, 0.0, 0.0]])
    _, cam = reproject(
        pt, 89.9999, 0.0, 900.0, centre=np.zeros(3), radius=5.0,
        image_size=IMG, return_camera=True,
    )
    assert np.isfinite(cam.right).all() and np.isfinite(cam.up).all()
    assert abs(cam.position[1]) < 5.0    # clamped below a true nadir view
    high = orbit_camera(
        np.zeros(3), elevation_deg=1e6, azimuth_deg=0.0, radius=5.0,
        focal=900.0, principal=(CX, CY),
    )
    assert high.position[1] == pytest.approx(5.0 * math.sin(math.radians(MAX_ABS_ELEVATION_DEG)))


def test_camera_basis_is_orthonormal_and_right_handed():
    cam = orbit_camera(
        np.array([0.3, 1.0, -0.5]), elevation_deg=33.0, azimuth_deg=-52.0,
        radius=7.0, focal=800.0, principal=(CX, CY), roll_deg=4.0,
    )
    basis = np.stack([cam.right, cam.up, cam.forward])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-9)
    # right x up = -forward: the image axes and optical axis form a right-handed
    # frame with v pointing down, which is what the projection formula assumes.
    np.testing.assert_allclose(np.cross(cam.right, cam.up), -cam.forward, atol=1e-9)


def test_reproject_rejects_an_all_nan_skeleton_without_an_explicit_camera():
    nan_pts = np.full((4, 3), np.nan)
    with pytest.raises(ValueError, match="no finite points"):
        reproject(nan_pts, 20.0, 0.0, 900.0)
    ok = reproject(nan_pts, 20.0, 0.0, 900.0, centre=np.zeros(3), radius=5.0)
    assert np.isnan(ok.uv).all()


def test_reproject_rejects_a_non_3d_trailing_axis():
    with pytest.raises(ValueError, match="must end in a 3-axis"):
        reproject(np.zeros((4, 2)), 0.0, 0.0, 900.0)


@pytest.mark.parametrize("bad", [{"radius": 0.0}, {"radius": -1.0}, {"focal": 0.0}])
def test_orbit_camera_rejects_degenerate_optics(bad):
    kwargs = dict(elevation_deg=0.0, azimuth_deg=0.0, radius=5.0, focal=900.0,
                  principal=(CX, CY))
    kwargs.update(bad)
    with pytest.raises(ValueError):
        orbit_camera(np.zeros(3), **kwargs)


# ------------------------------------------------------------------- framing
def test_auto_radius_makes_the_scene_fill_roughly_the_target_fraction():
    pts = np.array([[x, y, 0.0] for x in (-0.5, 0.5) for y in (0.0, 1.7)])
    r = auto_radius(pts, focal=900.0, image_size=IMG, fill=0.55)
    uv = reproject(pts, 0.0, 0.0, 900.0, centre=pts.mean(0), radius=r, image_size=IMG).uv
    span = (uv.max(0) - uv.min(0)).max()
    assert 0.2 * min(IMG) < span < 0.9 * min(IMG)


def test_fit_to_frame_is_a_similarity_transform_applied_once_per_clip():
    """Fitting must preserve relative motion -- it is a global scale + shift."""
    rng = np.random.default_rng(3)
    uv = rng.uniform(-4000, 6000, (12, 2, 13, 2))

    fitted, scale, offset = fit_projection_to_frame(uv, IMG, margin=0.1)

    np.testing.assert_allclose(fitted, uv * scale + offset, rtol=1e-5)
    assert 0 <= fitted[..., 0].min() and fitted[..., 0].max() <= IMG[0]
    assert 0 <= fitted[..., 1].min() and fitted[..., 1].max() <= IMG[1]
    # Ratios of inter-frame displacements survive a similarity transform.
    d_before = np.linalg.norm(np.diff(uv, axis=0), axis=-1)
    d_after = np.linalg.norm(np.diff(fitted, axis=0), axis=-1)
    np.testing.assert_allclose(d_after, d_before * scale, rtol=1e-4)


def test_fit_to_frame_tolerates_nan_and_an_empty_projection():
    uv = np.full((3, 1, 13, 2), np.nan)
    fitted, scale, offset = fit_projection_to_frame(uv, IMG)
    assert np.isnan(fitted).all() and scale == 1.0 and not offset.any()

    partial = np.full((2, 1, 4, 2), np.nan)
    partial[0, 0, 0] = [0.0, 0.0]
    partial[0, 0, 1] = [100.0, 100.0]
    fitted2, _, _ = fit_projection_to_frame(partial, IMG)
    assert np.isfinite(fitted2[0, 0, :2]).all()
    assert np.isnan(fitted2[1]).all()


# -------------------------------------------------------------- view sampling
def test_sample_views_is_deterministic_and_stays_inside_its_ranges():
    kwargs = dict(
        elevation_range=(15.0, 45.0), azimuth_range=(-75.0, 75.0),
        roll_range=(-6.0, 6.0), focal_range=(700.0, 1100.0),
    )
    a = sample_views(6, rng=np.random.default_rng(11), **kwargs)
    b = sample_views(6, rng=np.random.default_rng(11), **kwargs)
    assert [v.as_dict() for v in a] == [v.as_dict() for v in b]

    for v in a:
        assert 15.0 <= v.elevation_deg <= 45.0
        assert -75.0 <= v.azimuth_deg <= 75.0
        assert -6.0 <= v.roll_deg <= 6.0
        assert 700.0 <= v.focal <= 1100.0


def test_stratified_sampling_spreads_elevation_across_the_range():
    els = sorted(
        v.elevation_deg
        for v in sample_views(
            4, elevation_range=(15.0, 45.0), rng=np.random.default_rng(2), stratify=True
        )
    )
    # One view per 7.5-degree band, so consecutive views cannot collapse together.
    assert all(b - a > 0.0 for a, b in zip(els, els[1:]))
    assert els[-1] - els[0] > 15.0


def test_sample_views_rejects_a_non_positive_count():
    with pytest.raises(ValueError, match="n_views must be positive"):
        sample_views(0)


def test_project_with_camera_matches_reproject():
    pts = np.random.default_rng(5).uniform(-1, 1, (3, 4, 3))
    cam = orbit_camera(
        np.zeros(3), elevation_deg=25.0, azimuth_deg=-10.0, radius=6.0,
        focal=850.0, principal=(CX, CY),
    )
    direct = project_with_camera(pts, cam)
    via = reproject(pts, 25.0, -10.0, 850.0, centre=np.zeros(3), radius=6.0, image_size=IMG)
    np.testing.assert_allclose(direct.uv, via.uv, rtol=1e-5)
