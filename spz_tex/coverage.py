"""Whole-object camera planning and coverage estimation.

The pipeline needs the *entire* model seen by at least one camera, otherwise
faces never receive texels and the baked texture has holes.  Rather than
rendering to decide where to look, this module uses the bounding sphere of the
mesh (derived from ``mesh.vertices``, not assumed to be unit-sized) and a
deterministic ring of cameras:

* ``n_views >= 4``: ``n_views - 2`` cameras evenly spaced on an azimuth ring
  at +12 deg elevation, plus a near-top (+75 deg) and near-bottom (-75 deg)
  camera so poles are covered.  The pole cameras sit at the elevation clamp
  rather than a shallower angle: because the ring leans upwards, the lower
  mid-band (roughly -35 to -55 deg) is the hard one to reach, and a single
  -65 deg bottom camera leaves an azimuthal gap that hides a few percent of a
  sphere.  Steepening both poles closes that gap without degenerating the
  Y-up view direction.
* ``2 <= n_views < 4``: the azimuth ring only.
* ``n_views < 2``: a single front view.

Elevation is clamped to +/-75 deg so a Y-up camera never degenerates.
Coverage is estimated analytically from face normals and camera directions,
which is cheap enough to use as a sanity check before spending GPU time.

Adaptive planning
-----------------
:func:`plan_views` is the legacy fixed-count path and stays byte-compatible.
:func:`plan_views_adaptive` instead runs a deterministic greedy set cover over
a Fibonacci lattice of directions, scoring candidates by the **area** of faces
they newly cover (``dot(normal, to_camera) > 0.3``).  The two true poles are
always included first because no ring camera reaches the caps.  Coverage can
then be measured per face with :func:`face_coverage` and summarised with
:func:`coverage_report`.
"""

from __future__ import annotations

import numpy as np

from .camera import build_view
from .types import MeshData, ViewSpec

__all__ = [
    "coverage_report",
    "estimate_coverage",
    "face_coverage",
    "frame_view",
    "plan_views",
    "plan_views_adaptive",
]

#: Ring elevation in degrees for the main sweep (StableProjectorz-ish).
_RING_ELEVATION_DEG = 12.0
#: Elevation of the dedicated pole cameras (at the clamp; see module docstring).
_POLE_ELEVATION_DEG = 75.0
#: Hard clamp so ``up = (0, 1, 0)`` never becomes parallel to the view ray.
_MAX_ELEVATION_DEG = 75.0
#: A face counts as visible when ``dot(normal, to_camera)`` exceeds this.
#: A 0.30 dot-product margin means up to about 72.5 degrees off-axis; it is the
#: threshold the adaptive planner optimises and the one all coverage numbers
#: are reported against, so the planner and the report cannot disagree about
#: what "covered" means.
_FACING_THRESHOLD = 0.30
#: Kept as an explicit alias for readability in the greedy planner.
_ADAPTIVE_FACING_THRESHOLD = _FACING_THRESHOLD
#: Greedy stop: a candidate adding less than this fraction of the total surface
#: area is not worth another render.
_ADAPTIVE_MIN_GAIN = 0.01
#: Size of the Fibonacci candidate set.  240 directions put adjacent samples
#: roughly 8.6 degrees apart, dense enough that greedy selection is stable but
#: still cheap enough to evaluate for a 100k-face mesh.
_ADAPTIVE_CANDIDATES = 240


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def _bounding_sphere(mesh: MeshData) -> tuple[np.ndarray, float]:
    """Return ``(centroid, radius)`` of the mesh's bounding sphere.

    The centroid is the plain vertex mean and the radius is the maximum
    distance from it, so the sphere always encloses every vertex.  ``radius``
    is never zero, which keeps downstream divisions safe.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
        raise ValueError(
            f"mesh.vertices must be a non-empty (V, 3) array, got {vertices.shape}"
        )
    centroid = vertices.mean(axis=0)
    radius = float(np.linalg.norm(vertices - centroid, axis=1).max())
    if not np.isfinite(radius) or radius <= 1e-9:
        radius = 1.0
    return centroid, radius


def _sphere_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit direction (Y-up) for an azimuth/elevation pair in degrees."""
    az = np.radians(float(azimuth_deg))
    el = np.radians(float(np.clip(elevation_deg, -_MAX_ELEVATION_DEG, _MAX_ELEVATION_DEG)))
    cos_el = float(np.cos(el))
    return np.array(
        [np.sin(az) * cos_el, np.sin(el), np.cos(az) * cos_el],
        dtype=np.float64,
    )


def _framing_distance(
    radius: float, fov_y_deg: float, margin: float, aspect: float = 1.0
) -> float:
    """Distance at which a sphere of ``radius`` fits the frustum with margin.

    Uses the smaller of the vertical and horizontal half-angles so non-square
    renders stay fully framed; for a square image this reduces to
    ``radius / sin(fov_y / 2) * margin``.
    """
    half_y = np.radians(float(fov_y_deg)) * 0.5
    half_x = float(np.arctan(np.tan(half_y) * float(aspect)))
    half_min = min(float(half_y), half_x)
    sin_half = max(float(np.sin(half_min)), 1e-6)
    return float(radius) / sin_half * max(float(margin), 1.0)


def _face_geometry(
    mesh: MeshData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(normals, centres, areas)`` for every triangle.

    ``normals`` are unit-length geometric normals (counter-clockwise winding),
    ``centres`` are triangle centroids and ``areas`` are the true triangle
    areas (half the cross-product magnitude).  Degenerate triangles get a zero
    normal and zero area, so they can never dominate an area-weighted score.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty.reshape(0, 3), empty.reshape(0, 3), empty

    tri = vertices[faces]  # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    areas = 0.5 * lengths
    normals = cross / np.maximum(lengths[:, None], 1e-12)
    centres = tri.mean(axis=1)
    return normals, centres, areas


def _facing_matrix(
    normals: np.ndarray,
    centres: np.ndarray,
    eyes: np.ndarray,
    threshold: float = _FACING_THRESHOLD,
) -> np.ndarray:
    """Boolean ``(V, F)`` matrix: face seen from a camera at each eye.

    Uses the face *centroid* direction to the eye, exactly like
    :func:`estimate_coverage`, so a face with ``dot > threshold`` is considered
    seen well enough for texturing.
    """
    eyes = np.asarray(eyes, dtype=np.float64).reshape(-1, 3)
    seen = np.zeros((eyes.shape[0], normals.shape[0]), dtype=bool)
    for index, eye in enumerate(eyes):
        to_eye = eye[None, :] - centres
        distance = np.linalg.norm(to_eye, axis=1, keepdims=True)
        to_eye = to_eye / np.maximum(distance, 1e-12)
        facing = np.einsum("ij,ij->i", normals, to_eye)
        seen[index] = facing > threshold
    return seen


def _best_facing(
    normals: np.ndarray, centres: np.ndarray, eyes: np.ndarray
) -> np.ndarray:
    """Largest ``dot(normal, to_eye)`` per face over all cameras (``-inf`` if none)."""
    best = np.full(normals.shape[0], -np.inf, dtype=np.float64)
    for eye in np.asarray(eyes, dtype=np.float64).reshape(-1, 3):
        to_eye = eye[None, :] - centres
        distance = np.linalg.norm(to_eye, axis=1, keepdims=True)
        to_eye = to_eye / np.maximum(distance, 1e-12)
        best = np.maximum(best, np.einsum("ij,ij->i", normals, to_eye))
    return best


def _direction_label(direction: np.ndarray) -> str:
    """``az090_el+12``-style label for a unit view direction."""
    x, y, z = (float(component) for component in np.asarray(direction).reshape(3))
    azimuth = float(np.degrees(np.arctan2(x, z))) % 360.0
    elevation = float(np.degrees(np.arcsin(np.clip(y, -1.0, 1.0))))
    if abs(elevation) < 1e-9:
        elevation = 0.0
    return f"az{round(azimuth) % 360:03d}_el{round(elevation):+03d}"


def _fibonacci_directions(count: int, seed: int = 0) -> np.ndarray:
    """Deterministic, roughly uniform unit directions on the sphere.

    The usual Fibonacci spiral gives low-discrepancy coverage of the sphere.
    ``seed`` only rotates the whole set around Y (in whole degrees), so the
    same ``(count, seed)`` always yields the same directions and no RNG is
    involved.
    """
    count = max(1, int(count))
    indices = np.arange(count, dtype=np.float64) + 0.5
    polar = np.arccos(1.0 - 2.0 * indices / count)  # 0..pi
    golden_angle = np.pi * (1.0 + 5.0**0.5)
    azimuth = golden_angle * indices + np.radians(float(seed) % 360.0)
    sin_polar = np.sin(polar)
    return np.stack(
        (
            sin_polar * np.cos(azimuth),
            np.cos(polar),
            sin_polar * np.sin(azimuth),
        ),
        axis=1,
    )


def _frustum_planes(
    distance: float, radius: float
) -> tuple[float, float]:
    """Near/far planes enclosing a sphere ``radius`` at ``distance``."""
    near = max(0.01, float(distance) - float(radius) * 2.0)
    far = float(distance) + float(radius) * 3.0
    if far <= near:
        near = max(0.01, float(distance) - float(radius))
        far = float(distance) + float(radius)
    if far <= near:  # still degenerate (e.g. radius == 0)
        near = 0.01
        far = max(float(distance) + 1.0, near + 0.01)
    return float(near), float(far)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def frame_view(
    mesh: MeshData,
    eye,
    up=(0.0, 1.0, 0.0),
    fov_y_deg: float = 40.0,
    margin: float = 1.15,
    width: int = 1024,
    height: int = 1024,
) -> ViewSpec:
    """Frame the whole mesh from the direction of ``eye``.

    ``eye`` supplies the viewing *direction*; the camera is placed on the ray
    from the mesh centroid through ``eye`` at exactly the distance needed to
    keep the bounding sphere inside the frustum with ``margin`` headroom.  The
    camera aims at the centroid and gets near/far planes derived from the
    sphere, so the model is never clipped.
    """
    centroid, radius = _bounding_sphere(mesh)
    eye_v = np.asarray(eye, dtype=np.float64).reshape(-1)
    if eye_v.size != 3:
        raise ValueError(f"eye must be a 3-vector, got shape {eye_v.shape}")

    direction = eye_v - centroid
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        direction = np.array([0.0, 0.0, 1.0])
    else:
        direction = direction / length

    distance = _framing_distance(
        radius,
        fov_y_deg,
        margin,
        aspect=float(width) / float(height) if height else 1.0,
    )
    eye_out = centroid + direction * distance
    near, far = _frustum_planes(distance, radius)
    return build_view(
        eye=eye_out,
        target=centroid,
        up=up,
        fov_y_deg=fov_y_deg,
        near=near,
        far=far,
        width=width,
        height=height,
    )


def plan_views(
    mesh: MeshData,
    n_views: int = 6,
    fov_y_deg: float = 40.0,
    margin: float = 1.15,
    width: int = 1024,
    height: int = 1024,
    up=(0.0, 1.0, 0.0),
) -> list[ViewSpec]:
    """Plan ``n_views`` cameras that cover the whole model.

    See the module docstring for the placement scheme.  Every returned view is
    aimed at the mesh centroid, sits at a distance derived from the bounding
    sphere (``radius / sin(fov_y / 2) * margin``) and carries a label such as
    ``"az090_el+12"``, ``"top"`` or ``"bottom"``.

    Parameters
    ----------
    mesh:
        Mesh whose ``vertices`` define the bounding sphere.
    n_views:
        Number of cameras to produce; values below 1 are treated as 1.
    fov_y_deg:
        Vertical field of view in degrees.
    margin:
        Extra framing headroom; values below 1 are treated as 1.
    width, height:
        Render target size.
    up:
        World up vector used by every camera.
    """
    n_views = int(n_views)
    if n_views < 1:
        n_views = 1

    centroid, radius = _bounding_sphere(mesh)
    distance = _framing_distance(
        radius,
        fov_y_deg,
        margin,
        aspect=float(width) / float(height) if height else 1.0,
    )
    near, far = _frustum_planes(distance, radius)

    placements: list[tuple[np.ndarray, str]] = []

    if n_views < 2:
        placements.append(
            (
                _sphere_direction(0.0, 0.0),
                "az000_el+00",
            )
        )
    else:
        if n_views >= 4:
            ring_count = n_views - 2
            ring_azimuths = np.linspace(0.0, 360.0, ring_count, endpoint=False)
            for az in ring_azimuths:
                az = float(az) % 360.0
                el = _RING_ELEVATION_DEG
                placements.append(
                    (
                        _sphere_direction(az, el),
                        f"az{int(round(az)):03d}_el{int(round(el)):+03d}",
                    )
                )
            placements.append(
                (
                    _sphere_direction(0.0, _POLE_ELEVATION_DEG),
                    "top",
                )
            )
            placements.append(
                (
                    _sphere_direction(0.0, -_POLE_ELEVATION_DEG),
                    "bottom",
                )
            )
        else:
            ring_azimuths = np.linspace(0.0, 360.0, n_views, endpoint=False)
            for az in ring_azimuths:
                az = float(az) % 360.0
                el = _RING_ELEVATION_DEG
                placements.append(
                    (
                        _sphere_direction(az, el),
                        f"az{int(round(az)):03d}_el{int(round(el)):+03d}",
                    )
                )

    views: list[ViewSpec] = []
    for direction, label in placements:
        eye = centroid + direction * distance
        view = build_view(
            eye=eye,
            target=centroid,
            up=up,
            fov_y_deg=fov_y_deg,
            near=near,
            far=far,
            width=width,
            height=height,
        )
        views.append(view.with_label(label))
    return views


def face_coverage(mesh: MeshData, views: list[ViewSpec]) -> np.ndarray:
    """Per-face mask: is this face seen well enough by at least one view?

    A face counts as covered when the angle between its geometric normal and
    the direction from the face centroid to any camera eye is under roughly 70
    degrees, i.e. ``dot(normal, unit(eye - centroid)) > 0.30`` (the same rule
    :func:`estimate_coverage` uses).  No rendering is performed.

    Returns
    -------
    np.ndarray
        ``(F,)`` boolean array; all ``False`` for an empty mesh or no views.
    """
    normals, centres, _areas = _face_geometry(mesh)
    if normals.shape[0] == 0 or not views:
        return np.zeros(normals.shape[0], dtype=bool)
    eyes = np.asarray([view.eye for view in views], dtype=np.float64).reshape(-1, 3)
    return _facing_matrix(normals, centres, eyes).any(axis=0)


def estimate_coverage(mesh: MeshData, views: list[ViewSpec]) -> float:
    """Estimate what fraction of faces is seen by at least one camera.

    Thin wrapper over :func:`face_coverage`, kept for compatibility with the
    fixed-count pipeline and existing callers.  See that function for the
    facing rule.

    Returns
    -------
    float
        Fraction in ``[0, 1]``; 0.0 for an empty mesh or no views.
    """
    covered = face_coverage(mesh, views)
    if covered.size == 0:
        return 0.0
    return float(covered.mean())


def plan_views_adaptive(
    mesh: MeshData,
    target_coverage: float = 0.95,
    max_views: int = 12,
    min_views: int = 3,
    fov_y_deg: float = 40.0,
    margin: float = 1.15,
    width: int = 1024,
    height: int = 1024,
    up=(0.0, 1.0, 0.0),
    seed: int = 0,
) -> list[ViewSpec]:
    """Plan cameras greedily until the surface is covered well enough.

    Algorithm
    ---------
    1. Start with the two true poles (``+Y`` and ``-Y``).  No camera on a ring
       can see the caps, so they are mandatory rather than greedy choices.
    2. Build a deterministic Fibonacci lattice of ``~240`` candidate
       directions and pre-compute which faces each would see
       (``dot(normal, to_camera) > 0.3``).
    3. Repeatedly add the candidate with the largest **newly covered face
       area** (area-weighted, never face count) until the covered area reaches
       ``target_coverage``, ``max_views`` is hit, the best remaining candidate
       gains less than 1% of the surface, or no gains remain.

    The result is deterministic for a given ``(mesh, seed, ...)``; ``seed``
    only rotates the candidate lattice by whole degrees around Y.

    Parameters
    ----------
    mesh:
        Mesh whose vertices define the bounding sphere.
    target_coverage:
        Desired fraction of *surface area* covered, clamped to ``[0, 1]``.
    max_views, min_views:
        Hard cap and a floor on the number of views.  The two pole views mean
        the effective minimum is 2 even if a smaller value is requested; a
        ``max_views`` below 2 is raised to 2.
    fov_y_deg, margin, width, height, up:
        Camera framing, identical to :func:`plan_views`.
    """
    target = float(np.clip(float(target_coverage), 0.0, 1.0))
    max_views = max(2, int(max_views))
    min_views = min(max(2, int(min_views)), max_views)

    normals, centres, areas = _face_geometry(mesh)
    if normals.shape[0] == 0:
        return []

    centroid, radius = _bounding_sphere(mesh)
    aspect = float(width) / float(height) if height else 1.0
    distance = _framing_distance(radius, fov_y_deg, margin, aspect=aspect)
    near, far = _frustum_planes(distance, radius)

    # Pole directions first; the label and eye are exact, not clamped.
    poles = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    candidates = np.vstack((poles, _fibonacci_directions(_ADAPTIVE_CANDIDATES, seed)))
    eyes = centroid[None, :] + candidates * distance
    seen = _facing_matrix(
        normals, centres, eyes, threshold=_ADAPTIVE_FACING_THRESHOLD
    )

    total_area = float(areas.sum())
    chosen = [0, 1]
    covered = seen[0] | seen[1]
    selected = np.zeros(candidates.shape[0], dtype=bool)
    selected[:2] = True

    while len(chosen) < max_views:
        if not np.any(~selected):
            break
        if total_area > 0.0:
            gains = ((seen & ~covered) * areas).sum(axis=1) / total_area
        else:
            gains = np.zeros(candidates.shape[0], dtype=np.float64)
        gains[selected] = -np.inf
        best = int(np.argmax(gains))
        best_gain = float(gains[best])

        covered_area = (
            float(areas[covered].sum()) / total_area if total_area > 0.0 else 0.0
        )
        if len(chosen) >= min_views and (
            covered_area >= target or best_gain < _ADAPTIVE_MIN_GAIN
        ):
            break

        chosen.append(best)
        selected[best] = True
        covered |= seen[best]

    views: list[ViewSpec] = []
    for index in chosen:
        if index == 0:
            label = "top"
        elif index == 1:
            label = "bottom"
        else:
            label = _direction_label(candidates[index])
        eye = centroid + candidates[index] * distance
        views.append(
            build_view(
                eye=eye,
                target=centroid,
                up=up,
                fov_y_deg=fov_y_deg,
                near=near,
                far=far,
                width=width,
                height=height,
            ).with_label(label)
        )
    return views


def coverage_report(mesh: MeshData, views: list[ViewSpec]) -> dict:
    """Summarise how well ``views`` cover the mesh.

    Returns
    -------
    dict
        ``face_fraction``: fraction of triangles covered (unweighted).
        ``area_fraction``: fraction of surface area covered (the number the
        adaptive planner optimises).
        ``worst_direction``: ``(azimuth_deg, elevation_deg)`` pointing at the
        largest uncovered region, measured from an area-weighted mean of the
        uncovered face normals.  When everything is covered, the normal of the
        face with the weakest best-case facing is used instead.  Azimuth is in
        ``[0, 360)`` and elevation in ``[-90, 90]``; ``(0.0, 0.0)`` for an
        empty mesh.
    """
    normals, centres, areas = _face_geometry(mesh)
    covered = face_coverage(mesh, views)
    if normals.shape[0] == 0:
        return {
            "face_fraction": 0.0,
            "area_fraction": 0.0,
            "worst_direction": (0.0, 0.0),
        }

    total_area = float(areas.sum())
    face_fraction = float(covered.mean())
    area_fraction = (
        float(areas[covered].sum()) / total_area if total_area > 0.0 else 0.0
    )

    direction = np.zeros(3, dtype=np.float64)
    if not covered.all():
        weights = areas * (~covered)
        mass = float(weights.sum())
        if mass > 0.0:
            direction = (normals * weights[:, None]).sum(axis=0) / mass
    if float(np.linalg.norm(direction)) <= 1e-12:
        if views:
            eyes = np.asarray(
                [view.eye for view in views], dtype=np.float64
            ).reshape(-1, 3)
            best = _best_facing(normals, centres, eyes)
            weak = int(np.argmax(-best))
            direction = normals[weak]
        else:
            direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    length = float(np.linalg.norm(direction))
    if length > 1e-12:
        direction = direction / length
    azimuth = float(np.degrees(np.arctan2(direction[0], direction[2]))) % 360.0
    if azimuth >= 360.0:  # float modulo can round up to 360.0
        azimuth = 0.0
    elevation = float(
        np.degrees(np.arcsin(np.clip(direction[1], -1.0, 1.0)))
    )
    return {
        "face_fraction": face_fraction,
        "area_fraction": area_fraction,
        "worst_direction": (azimuth, elevation),
    }
