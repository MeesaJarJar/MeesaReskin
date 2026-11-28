"""Per-vertex UV projection for meshes that must keep their existing rig.

``xatlas`` (used by :mod:`spz_tex.ingest` when a mesh has no UVs) rebuilds the
vertex list: it splits, welds and reorders vertices to build charts.  That is
exactly what must *not* happen to a skinned GLB, because ``JOINTS_0`` and
``WEIGHTS_0`` are indexed by the original vertex order.  Rebuilding the buffer
silently binds every weight to the wrong bone.

This module takes the opposite approach: it computes **one UV per existing
vertex** with a closed-form projection.  Vertex count, order, indices, skin
attributes and animation data are never touched.  The price is geometric
accuracy:

* texel density varies with the angle between a face and its projection axis;
* hard seams exist where neighbouring vertices land in different cells (box),
  or across the +/-180 degree wrap (spherical/cylindrical);
* a quadruped's legs, ears and muzzle are foreshortened by axis projection.

``"planar"`` is the extra, seam-free option: one continuous projection through
the thinnest bbox axis.  It overlaps the front and back of a model in UV space
but cannot smear a micro-triangle across distant atlas cells, which is what a
per-vertex six-cell box map does whenever three neighbouring vertices fall in
three different cells.  ``"triplanar"`` blends the three plane projections with
smooth normal weights instead: no cell jumps and no collapsed axis, at the cost
of shear and overlap.

For a rigged asset that is the accepted cost.  The UVs are an approximate
*texture carrier*, not a production unwrap: bake at high resolution and let the
atlas inpaint/seam blend hide the projective distortion.

All methods are vectorised, deterministic (same input -> byte-identical UVs)
and clamp into ``[padding, 1 - padding]``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["UvProjectionError", "project_uvs", "project_uvs_for_mesh"]

#: Methods accepted by :func:`project_uvs`.
METHODS = ("box", "spherical", "cylindrical", "planar", "triplanar")

#: Box packing: six axis/sign cells laid out over three columns and two rows,
#: matching :func:`spz_tex.ingest.box_project_uv`.
_BOX_COLUMNS = 3
_BOX_ROWS = 2


class UvProjectionError(ValueError):
    """Raised when positions/normals or the projection options are unusable."""


def _as_positions(vertices: np.ndarray) -> np.ndarray:
    array = np.asarray(vertices, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise UvProjectionError(
            f"vertices must have shape (V, 3), got {array.shape}"
        )
    if array.shape[0] == 0:
        raise UvProjectionError("cannot project an empty vertex array")
    if not np.all(np.isfinite(array)):
        raise UvProjectionError("vertices contain NaN or infinite values")
    return array


def _as_normals(normals: np.ndarray | None, count: int) -> np.ndarray | None:
    if normals is None:
        return None
    array = np.asarray(normals, dtype=np.float64)
    if array.shape != (count, 3):
        raise UvProjectionError(
            f"normals must have shape ({count}, 3), got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise UvProjectionError("normals contain NaN or infinite values")
    return array


def _check_options(method: str, padding: float) -> tuple[str, float]:
    key = str(method).strip().lower()
    if key not in METHODS:
        raise UvProjectionError(
            f"unknown projection method {method!r}; expected one of {METHODS}"
        )
    pad = float(padding)
    if not np.isfinite(pad) or not 0.0 <= pad < 0.5:
        raise UvProjectionError(f"padding must be in [0, 0.5), got {padding!r}")
    return key, pad


def _finish(uv: np.ndarray, padding: float) -> np.ndarray:
    """Clamp into the padded square and return float32 ``(V, 2)``."""
    uv = np.asarray(uv, dtype=np.float64)
    if padding > 0.0:
        uv = np.clip(uv, padding, 1.0 - padding)
    else:
        uv = np.clip(uv, 0.0, 1.0)
    return uv.astype(np.float32)


def _bbox(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    extent = high - low
    flat = extent <= 1e-12
    safe = np.where(flat, 1.0, extent)
    normalized = np.where(flat, 0.5, (vertices - low) / safe)
    return low, high, extent, normalized


def _dominant_axis(
    vertices: np.ndarray, normals: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex dominant box axis and sign of that axis.

    The normal decides when one is supplied and usable (the requirement for a
    per-vertex box map).  Degenerate normals fall back to the direction from the
    bounding-box centre, so a normal-less mesh still maps coherently.
    """
    if normals is not None:
        length = np.linalg.norm(normals, axis=1)
        usable = length > 1e-9
        direction = np.zeros_like(normals)
        direction[usable] = normals[usable] / length[usable, None]
    else:
        usable = np.zeros(vertices.shape[0], dtype=bool)
        direction = np.zeros_like(vertices)

    if not np.all(usable):
        centre = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
        fallback = vertices - centre
        fallback_length = np.linalg.norm(fallback, axis=1)
        keep = (~usable) & (fallback_length > 1e-12)
        direction[keep] = fallback[keep] / fallback_length[keep, None]
        # A vertex exactly at the centre has no direction; +Z is arbitrary but
        # deterministic (and only ever reached by degenerate input).
        direction[(~usable) & (~keep)] = (0.0, 0.0, 1.0)

    axis = np.argmax(np.abs(direction), axis=1)
    sign = (direction[np.arange(vertices.shape[0]), axis] < 0.0).astype(np.int64)
    return axis, sign


def _box(vertices: np.ndarray, normals: np.ndarray | None, padding: float) -> np.ndarray:
    _, _, _, normalized = _bbox(vertices)
    axis, sign = _dominant_axis(vertices, normals)
    cell = axis * 2 + sign

    # The two axes that are not the dominant one, in ascending order:
    # X -> (Y, Z), Y -> (X, Z), Z -> (X, Y).
    u_axis = np.where(axis == 0, 1, 0)
    v_axis = np.where(axis == 2, 1, 2)
    rows = np.arange(vertices.shape[0])
    u_local = normalized[rows, u_axis]
    v_local = normalized[rows, v_axis]

    cell_width = 1.0 / _BOX_COLUMNS
    cell_height = 1.0 / _BOX_ROWS
    column = cell % _BOX_COLUMNS
    row = cell // _BOX_COLUMNS
    return np.stack(
        [
            (column + u_local) * cell_width,
            (row + v_local) * cell_height,
        ],
        axis=1,
    )


def _long_axis(vertices: np.ndarray) -> int:
    _, _, extent, _ = _bbox(vertices)
    return int(np.argmax(extent))


def _spherical(vertices: np.ndarray, padding: float) -> np.ndarray:
    """Longitude/latitude around the longest bbox axis.

    ``u`` is longitude (0..1 around) and ``v`` latitude (0 at the -axis pole, 1
    at the +axis pole).  The +/-180 degree wrap is *left in place*: two adjacent
    vertices can jump from ``u ~ 1`` to ``u ~ 0``, which is the seam.  Closing it
    would require duplicating vertices, i.e. changing the rig.
    """
    axis = _long_axis(vertices)
    low, high, extent, _ = _bbox(vertices)
    other = [index for index in range(3) if index != axis]
    a1, a2 = other

    # Centre, then scale every axis by the *same* factor: per-axis bbox
    # normalisation would turn a 0.03-wide wobble into a full-scale angle and
    # destroy longitude.
    centre = (low + high) * 0.5
    scale = max(float(extent.max()) * 0.5, 1e-12)
    centred = (vertices - centre) / scale

    angle = np.arctan2(centred[:, a2], centred[:, a1])
    u = angle / (2.0 * np.pi) + 0.5

    radius = np.linalg.norm(centred, axis=1)
    safe = np.where(radius > 1e-12, radius, 1.0)
    latitude = np.arcsin(np.clip(centred[:, axis] / safe, -1.0, 1.0))
    latitude = np.where(radius > 1e-12, latitude, 0.0)
    v = latitude / np.pi + 0.5
    return np.stack([u, v], axis=1)


def _cylindrical(vertices: np.ndarray, padding: float) -> np.ndarray:
    """Angle around Y, scaled height along it.

    Y is the default because a standing character wraps naturally around the
    vertical axis.  For a model that is nearly flat in Y (a plate, a terrain
    patch) the longest bbox axis is used instead.  The angular coordinate wraps
    (seam at +/-180 degrees); height is normalised by the bounding box.  Both
    coordinates share the full square, so the cylinder is packed as one 1x1
    cell.
    """
    low, high, extent, _ = _bbox(vertices)
    axis = 1 if extent[1] >= 0.25 * float(extent.max()) else int(np.argmax(extent))
    other = [index for index in range(3) if index != axis]
    a1, a2 = other

    centre = (low + high) * 0.5
    dx = vertices[:, a1] - centre[a1]
    dz = vertices[:, a2] - centre[a2]
    u = np.arctan2(dz, dx) / (2.0 * np.pi) + 0.5
    height = (vertices[:, axis] - low[axis]) / max(float(extent[axis]), 1e-12)
    return np.stack([u, height], axis=1)


def _planar(vertices: np.ndarray, padding: float) -> np.ndarray:
    """Single continuous projection through the thinnest bbox axis.

    This is the no-seam fallback: one face of the box, with the two remaining
    axes scaled to their bounding box.  It cannot smear a triangle across
    distant atlas cells because every vertex shares one coordinate frame, at
    the cost of overlapping the front and back of the model in UV space.
    """
    _, _, extent, normalized = _bbox(vertices)
    plane = int(np.argmin(extent))
    other = [index for index in range(3) if index != plane]
    # Longest remaining axis becomes u (the dog's length), so the projection is
    # landscape rather than portrait.
    other.sort(key=lambda index: extent[index], reverse=True)
    return normalized[:, other]


def _triplanar(
    vertices: np.ndarray, normals: np.ndarray | None, padding: float
) -> np.ndarray:
    """Blend the three planar projections with smooth normal weights.

    Each vertex gets a weighted average of its side/top/front projections.  The
    weights are ``|normal|^4``, so a surface facing one axis is projected almost
    exclusively through it, while curved transitions blend.  Unlike a packed box
    map there are no cell jumps, and unlike a single plane no axis collapses to
    zero area.  The cost is UV overlap (front and back share texels) and some
    projective shear.
    """
    _, _, _, normalized = _bbox(vertices)

    if normals is None:
        direction = normalized - 0.5
    else:
        direction = normals
    length = np.linalg.norm(direction, axis=1)
    unit = np.zeros_like(direction, dtype=np.float64)
    usable = length > 1e-9
    unit[usable] = direction[usable] / length[usable, None]
    if not np.all(usable):
        fallback = normalized - 0.5
        fallback_length = np.linalg.norm(fallback, axis=1)
        keep = (~usable) & (fallback_length > 1e-12)
        unit[keep] = fallback[keep] / fallback_length[keep, None]
        unit[(~usable) & (~keep)] = (0.0, 0.0, 1.0)

    weights = np.abs(unit) ** 4
    total = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, total, out=np.full_like(weights, 1.0 / 3.0), where=total > 1e-12)

    # X -> (y, z), Y -> (x, z), Z -> (x, y).  Adjacent projections share one
    # coordinate, which keeps the blend from spinning near a 45-degree edge.
    side = normalized[:, [1, 2]]
    top = normalized[:, [0, 2]]
    front = normalized[:, [0, 1]]

    uv = (
        weights[:, 0, None] * side
        + weights[:, 1, None] * top
        + weights[:, 2, None] * front
    )
    return uv


def project_uvs(
    vertices,
    normals=None,
    *,
    method: str = "box",
    padding: float = 0.01,
) -> np.ndarray:
    """Project ``vertices`` to per-vertex UVs without touching topology.

    Parameters
    ----------
    vertices:
        ``(V, 3)`` array-like of positions.
    normals:
        Optional ``(V, 3)`` array-like.  Used by ``"box"`` to choose each
        vertex's dominant axis and by ``"triplanar"`` to weight the three
        projections; when absent (or for a zero-length normal) the direction
        from the bounding-box centre is used instead.  Spherical, cylindrical
        and planar ignore normals.
    method:
        ``"box"`` (six cells in a 3x2 grid), ``"spherical"`` (longitude/latitude
        around the longest bbox axis), ``"cylindrical"`` (angle around the
        longest axis plus height), ``"planar"`` (one continuous projection
        through the thinnest bbox axis) or ``"triplanar"`` (smoothly weighted
        blend of the side/top/front projections).
    padding:
        Inset in UV units, in ``[0, 0.5)``.  Every result is clamped into
        ``[padding, 1 - padding]``.

    Returns
    -------
    numpy.ndarray
        ``(V, 2)`` ``float32`` in ``[0, 1]``, one row per input vertex, in the
        input's order.

    Notes
    -----
    Every method is an approximate projection: texel density varies across the
    surface and seams exist at cell boundaries (box) or at the angular wrap
    (spherical/cylindrical).  ``"planar"`` trades overlap for having no seam at
    all, which makes it the safe choice for a connected organic mesh whose
    vertices cannot be split.  Spherical and cylindrical are included for
    completeness and for round objects; a quadruped is best served by
    ``"planar"`` or ``"box"`` when its vertices can be duplicated.
    """
    key, pad = _check_options(method, padding)
    positions = _as_positions(vertices)
    normal_array = _as_normals(normals, positions.shape[0])

    if key == "box":
        uv = _box(positions, normal_array, pad)
    elif key == "spherical":
        uv = _spherical(positions, pad)
    elif key == "planar":
        uv = _planar(positions, pad)
    elif key == "triplanar":
        uv = _triplanar(positions, normal_array, pad)
    else:
        uv = _cylindrical(positions, pad)
    return _finish(uv, pad)


def project_uvs_for_mesh(
    mesh,
    *,
    method: str = "box",
    padding: float = 0.01,
) -> np.ndarray:
    """Convenience wrapper for a ``trimesh.Trimesh`` or ``MeshData``.

    Reads ``mesh.vertices`` and (when present) ``mesh.normals`` -- trimesh
    exposes both ``normals`` and ``vertex_normals``; ``MeshData`` uses
    ``normals``.
    """
    try:
        vertices = mesh.vertices
    except AttributeError as exc:  # pragma: no cover - defensive
        raise UvProjectionError("mesh object has no .vertices") from exc
    normals = getattr(mesh, "normals", None)
    if normals is None:
        normals = getattr(mesh, "vertex_normals", None)
    return project_uvs(vertices, normals, method=method, padding=padding)
