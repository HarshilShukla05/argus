"""Synthetic pinhole camera for turning 3D skeletons into 2D pixel tracks.

Why this exists
---------------
NTU RGB+D is our only large source with clean, pre-annotated two-person
skeletons -- and its three Kinects sit at *subject height*, at horizontal
angles of -45 deg, 0 deg, +45 deg (Shahroudy et al., CVPR 2016, Sec. 3). Real
CCTV is mounted well above head height and looks down at an oblique angle. A
model trained on NTU's native views learns a pose distribution our deployment
cameras never produce: from below-ish, a punch extends *across* the frame; from
15 m up at 30 deg, it extends *down* it.

So we do not use NTU's own 2D projections at all. We take the 3D joints, orbit
a virtual camera to CCTV-like elevations, and re-render. This both closes the
viewpoint gap and multiplies the dataset by the number of views we sample.

Coordinate conventions
----------------------
World frame is right-handed, OpenGL style::

    +X right, +Y up, +Z toward the default (azimuth=0, elevation=0) camera

The camera orbits the scene centre on a sphere::

    direction = (cos(el) sin(az),  sin(el),  cos(el) cos(az))
    position  = centre + radius * direction

so ``elevation = 0`` is level with the scene centre and ``elevation = +30``
means the camera is raised and looking *down* -- the CCTV case. Azimuth sweeps
horizontally, matching NTU's own -45/0/+45 convention in sign and units.

Image frame is the usual raster one: ``u`` grows right, ``v`` grows **down**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

#: Beyond this the world-up vector and the view direction are near-parallel and
#: the camera roll becomes numerically undefined. A true nadir view is useless
#: to us anyway (a person projects to a blob), so we clamp rather than special-case.
MAX_ABS_ELEVATION_DEG: float = 89.0

#: Points closer than this along the optical axis are behind/at the pinhole.
NEAR_PLANE: float = 1e-4


class Projection(NamedTuple):
    """Result of `reproject`.

    Attributes:
        uv: (..., 2) float32 pixel coordinates, NaN for points behind the camera
            or NaN on input.
        depth: (...,) float32 distance along the optical axis, NaN where invalid.
            Not used for rendering, but it is what lets a caller reason about
            who is in front of whom.
    """

    uv: np.ndarray
    depth: np.ndarray


@dataclass(frozen=True, slots=True)
class Camera:
    """A resolved synthetic camera: everything `reproject` needs, made explicit."""

    position: np.ndarray        # (3,) world
    right: np.ndarray           # (3,) world, image +u
    up: np.ndarray              # (3,) world, image -v
    forward: np.ndarray         # (3,) world, optical axis
    focal: float                # pixels
    principal: tuple[float, float]
    elevation_deg: float
    azimuth_deg: float
    roll_deg: float
    radius: float


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return v / n


def orbit_camera(
    centre: np.ndarray,
    *,
    elevation_deg: float,
    azimuth_deg: float,
    radius: float,
    focal: float,
    principal: tuple[float, float],
    roll_deg: float = 0.0,
) -> Camera:
    """Build a camera orbiting `centre` at the given spherical angles.

    Args:
        centre: (3,) world point the camera looks at.
        elevation_deg: Degrees above the horizontal plane through `centre`.
            Positive means raised and looking down. Clamped to
            +/-`MAX_ABS_ELEVATION_DEG`.
        azimuth_deg: Degrees around the world +Y axis; 0 places the camera on +Z.
        radius: Distance from `centre` to the pinhole, in world units.
        focal: Focal length in pixels.
        principal: (cx, cy) principal point in pixels.
        roll_deg: Rotation of the image plane about the optical axis. Real
            cameras are never perfectly level; a few degrees of roll is cheap
            and honest augmentation.

    Returns:
        A fully resolved `Camera`.
    """
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    if focal <= 0:
        raise ValueError(f"focal must be positive, got {focal}")

    centre = np.asarray(centre, dtype=np.float64).reshape(3)
    el = math.radians(
        float(np.clip(elevation_deg, -MAX_ABS_ELEVATION_DEG, MAX_ABS_ELEVATION_DEG))
    )
    az = math.radians(float(azimuth_deg))

    direction = np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        dtype=np.float64,
    )
    position = centre + radius * direction
    forward = _unit(centre - position)

    world_up = np.array([0.0, 1.0, 0.0])
    right = _unit(np.cross(forward, world_up))
    up = np.cross(right, forward)

    if roll_deg:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        right, up = c * right + s * up, -s * right + c * up

    return Camera(
        position=position,
        right=right,
        up=up,
        forward=forward,
        focal=float(focal),
        principal=(float(principal[0]), float(principal[1])),
        elevation_deg=float(elevation_deg),
        azimuth_deg=float(azimuth_deg),
        roll_deg=float(roll_deg),
        radius=float(radius),
    )


def project_with_camera(points_3d: np.ndarray, camera: Camera) -> Projection:
    """Apply a resolved `Camera` to an array of world points.

    Args:
        points_3d: (..., 3) world coordinates. NaN propagates.
        camera: From `orbit_camera`.

    Returns:
        `Projection` with `uv` (..., 2) and `depth` (...,).
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"points_3d must end in a 3-axis, got {pts.shape}")

    rel = pts - camera.position
    basis = np.stack([camera.right, camera.up, camera.forward])   # (3, 3) rows
    cam = rel @ basis.T                                            # (..., 3)

    z = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = camera.principal[0] + camera.focal * cam[..., 0] / z
        v = camera.principal[1] - camera.focal * cam[..., 1] / z

    invalid = ~np.isfinite(z) | (z <= NEAR_PLANE)
    u = np.where(invalid, np.nan, u)
    v = np.where(invalid, np.nan, v)
    depth = np.where(invalid, np.nan, z)

    return Projection(
        uv=np.stack([u, v], axis=-1).astype(np.float32),
        depth=depth.astype(np.float32),
    )


def reproject(
    skeleton_3d: np.ndarray,
    elevation_deg: float,
    azimuth_deg: float,
    focal: float,
    *,
    centre: np.ndarray | None = None,
    radius: float | None = None,
    principal: tuple[float, float] | None = None,
    image_size: tuple[int, int] = (1280, 720),
    roll_deg: float = 0.0,
    return_camera: bool = False,
) -> Projection | tuple[Projection, Camera]:
    """Render a 3D skeleton to 2D from a synthetic camera at an arbitrary pose.

    This is the core of the NTU domain-gap defence: one 3D take becomes as many
    2D clips as we care to sample viewpoints for.

    Args:
        skeleton_3d: (..., 3) world coordinates, any leading shape -- typically
            (T, P, 25, 3) or (T, P, 13, 3). NaN entries project to NaN.
        elevation_deg: Camera elevation above the scene centre, degrees.
            Positive = looking down, the CCTV regime. Clamped to
            +/-`MAX_ABS_ELEVATION_DEG`.
        azimuth_deg: Camera azimuth about world +Y, degrees. 0 = on the +Z axis.
        focal: Focal length in pixels.
        centre: (3,) look-at point. Defaults to the NaN-safe mean of
            `skeleton_3d`, i.e. the scene centroid over the whole clip -- so the
            camera stays fixed while people move, as a real one does.
        radius: Distance from centre to pinhole in world units. Defaults to
            `auto_radius`, chosen so the action fills a sensible slice of frame.
        principal: (cx, cy) in pixels. Defaults to the image centre.
        image_size: (width, height); only used to derive defaults.
        roll_deg: Image-plane roll in degrees.
        return_camera: Also return the resolved `Camera`.

    Returns:
        A `Projection`, or ``(Projection, Camera)`` when `return_camera` is set.

    Raises:
        ValueError: If `skeleton_3d` has no finite points and `centre`/`radius`
            were not supplied, since there is then nothing to aim at.
    """
    pts = np.asarray(skeleton_3d, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"skeleton_3d must end in a 3-axis, got {pts.shape}")

    finite = np.isfinite(pts).all(axis=-1)
    if centre is None or radius is None:
        if not finite.any():
            raise ValueError(
                "skeleton_3d contains no finite points; supply centre and radius "
                "explicitly if you really mean to project an empty skeleton"
            )
    if centre is None:
        centre = np.nanmean(pts.reshape(-1, 3)[finite.reshape(-1)], axis=0)
    if radius is None:
        radius = auto_radius(pts, focal=focal, image_size=image_size)
    if principal is None:
        principal = (image_size[0] / 2.0, image_size[1] / 2.0)

    camera = orbit_camera(
        np.asarray(centre, dtype=np.float64),
        elevation_deg=elevation_deg,
        azimuth_deg=azimuth_deg,
        radius=radius,
        focal=focal,
        principal=principal,
        roll_deg=roll_deg,
    )
    proj = project_with_camera(pts, camera)
    return (proj, camera) if return_camera else proj


def auto_radius(
    points_3d: np.ndarray,
    *,
    focal: float,
    image_size: tuple[int, int],
    fill: float = 0.55,
    min_radius: float = 0.5,
) -> float:
    """Pick an orbit radius so the scene occupies roughly `fill` of the frame.

    Uses the bounding sphere of all finite points: at distance `d` a sphere of
    radius `e` subtends about ``2 f e / d`` pixels, so solving for the target
    pixel extent gives the radius. The extra ``+e`` keeps the pinhole outside
    the scene when the target extent is large.

    Args:
        points_3d: (..., 3) world coordinates; NaN ignored.
        focal: Focal length in pixels.
        image_size: (width, height) in pixels.
        fill: Target fraction of the *shorter* image axis to cover.
        min_radius: Floor, so a degenerate (single-point) scene still works.

    Returns:
        A positive radius in world units.
    """
    pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=-1)]
    if pts.size == 0:
        return max(min_radius, 1.0)

    centre = pts.mean(axis=0)
    extent = float(np.linalg.norm(pts - centre, axis=-1).max())
    if extent < 1e-6:
        return max(min_radius, 1.0)

    target_px = max(1.0, fill * min(image_size))
    return max(min_radius, 2.0 * focal * extent / target_px + extent)


def fit_projection_to_frame(
    uv: np.ndarray,
    image_size: tuple[int, int],
    *,
    margin: float = 0.08,
    max_upscale: float = 4.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Uniformly scale+translate a whole clip's projection to sit inside the frame.

    A uniform scale plus a translation in the image plane is exactly equivalent
    to choosing a different focal length and principal point, so this stays a
    valid pinhole rendering -- no perspective is faked. Crucially the transform
    is computed **once over the whole clip**, not per frame: a per-frame fit
    would cancel out the very translation that carries the motion signal.

    Args:
        uv: (..., 2) projected pixels, NaN allowed.
        image_size: (width, height).
        margin: Fraction of each axis kept clear at the borders.
        max_upscale: Cap on magnification, so a tiny far-away scene is not blown
            up into implausible resolution.

    Returns:
        ``(uv_fitted, scale, offset)`` where ``uv_fitted = uv * scale + offset``.
    """
    uv = np.asarray(uv, dtype=np.float64)
    w, h = float(image_size[0]), float(image_size[1])
    flat = uv.reshape(-1, 2)
    flat = flat[np.isfinite(flat).all(axis=-1)]
    if flat.size == 0:
        return uv.astype(np.float32), 1.0, np.zeros(2, np.float32)

    lo, hi = flat.min(axis=0), flat.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    avail = np.array([w * (1 - 2 * margin), h * (1 - 2 * margin)])
    scale = float(min(np.min(avail / span), max_upscale))

    centre_src = 0.5 * (lo + hi)
    offset = np.array([w / 2.0, h / 2.0]) - scale * centre_src
    return (uv * scale + offset).astype(np.float32), scale, offset.astype(np.float32)


@dataclass(frozen=True, slots=True)
class ViewSpec:
    """One sampled synthetic viewpoint."""

    elevation_deg: float
    azimuth_deg: float
    roll_deg: float
    focal: float

    def as_dict(self) -> dict[str, float]:
        return {
            "elevation_deg": self.elevation_deg,
            "azimuth_deg": self.azimuth_deg,
            "roll_deg": self.roll_deg,
            "focal": self.focal,
        }


def sample_views(
    n_views: int,
    *,
    elevation_range: tuple[float, float] = (15.0, 45.0),
    azimuth_range: tuple[float, float] = (-75.0, 75.0),
    roll_range: tuple[float, float] = (-6.0, 6.0),
    focal_range: tuple[float, float] = (700.0, 1100.0),
    rng: np.random.Generator | None = None,
    stratify: bool = True,
) -> list[ViewSpec]:
    """Sample synthetic CCTV viewpoints.

    Defaults describe a typical fixed surveillance install: mounted high enough
    to see over a crowd (15-45 deg down), pointed across a space rather than at
    one spot (+/-75 deg azimuth), roughly but not perfectly level.

    Args:
        n_views: How many viewpoints to draw.
        elevation_range: (min, max) degrees above horizontal.
        azimuth_range: (min, max) degrees.
        roll_range: (min, max) degrees of image roll.
        focal_range: (min, max) focal length in pixels.
        rng: Source of randomness. Pass a seeded generator for reproducibility.
        stratify: Spread elevations and azimuths evenly over their ranges with
            jitter, instead of drawing independently. With the 2-6 views per
            clip we actually use, plain uniform sampling clumps badly.

    Returns:
        `n_views` `ViewSpec`s.
    """
    if n_views <= 0:
        raise ValueError(f"n_views must be positive, got {n_views}")
    rng = rng if rng is not None else np.random.default_rng()

    def draw(rng_range: tuple[float, float]) -> np.ndarray:
        lo, hi = float(rng_range[0]), float(rng_range[1])
        if not stratify or n_views == 1:
            return rng.uniform(lo, hi, size=n_views)
        edges = np.linspace(lo, hi, n_views + 1)
        return edges[:-1] + rng.uniform(0.0, 1.0, size=n_views) * np.diff(edges)

    els = draw(elevation_range)
    azs = rng.permutation(draw(azimuth_range))
    rolls = rng.uniform(roll_range[0], roll_range[1], size=n_views)
    focals = rng.uniform(focal_range[0], focal_range[1], size=n_views)

    return [
        ViewSpec(float(e), float(a), float(r), float(f))
        for e, a, r, f in zip(els, azs, rolls, focals, strict=True)
    ]
