"""Pure-numpy CPU G-buffer rasteriser.

StableProjectorz renders its depth ControlNet conditioning with OpenGL, but the
whole pipeline only needs *geometry* buffers, not colour: linear depth, world
position and world normal per pixel.  This module reproduces those buffers with
numpy only, so the CLI has no GPU / OpenGL / moderngl dependency.

The rasteriser is deliberately simple and forgiving:

* No backface culling.  Open shells, single-sided planes and thin geometry all
  produce depth, which matters because diffusion back-projection needs both
  sides of an unclosed mesh.
* No near-plane clipping.  Triangles with any vertex closer than the near plane
  are dropped wholesale, so the mesh must not intersect the camera.  Models are
  normalised to a unit bounding sphere centred on the origin, so a camera at
  ``distance > radius + near`` never triggers this.
* No far-plane clipping either: pixels whose linear depth lands on or past the
  far plane are simply marked uncovered.
* Perspective-correct attribute interpolation (divide by clip ``w``), so
  ``world_pos`` is exact even on steeply foreshortened triangles.  Depth is
  stored as the positive view-space distance ``-z_view`` (linearly interpolated
  in that same perspective-correct space) and only converted to the 0..1
  StableProjectorz encoding at the end.

Geometry is processed in two passes.  A vectorised prepass transforms every
vertex once and rejects triangles that are behind the camera, off-screen,
degenerate, sub-pixel or implausibly large (a bounding box covering more than
90 % of the frame usually means a broken projection matrix).  Only the
survivors enter the Python loop, and each survivor is rasterised with
``meshgrid``-style broadcasting over its own screen-space bounding box -- never
per pixel.  That keeps a 500k-triangle mesh bounded: most triangles die in the
prepass, and the remainder cost only their own pixel coverage.

``render_view`` also records the :class:`~spz_tex.types.ViewSpec` on the
returned buffer as ``_view`` (mirroring the ``_label`` convention on
``ViewSpec``) so that :func:`as_controlnet_normals` can rotate world-space
normals into camera space without a second argument.  ``ViewRender`` itself is
a plain dataclass with no camera field, so the attribute is optional and purely
informational.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .types import MeshData, ViewRender, ViewSpec

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from PIL import Image

__all__ = [
    "NORMALS_BACKGROUND",
    "as_controlnet_depth",
    "as_controlnet_normals",
    "render_view",
]

#: Neutral colour painted where no geometry covers a pixel of the normals
#: conditioning image.  This is the single source of truth for the backdrop:
#: :mod:`spz_tex.artmask` imports it to recognise the leaked variant in the
#: diffusion output.
NORMALS_BACKGROUND: tuple[int, int, int] = (128, 128, 255)

#: A triangle whose bounding box exceeds this fraction of the frame is treated
#: as a broken projection and dropped.
_MAX_BBOX_FRACTION = 0.9

#: Triangles smaller than this many pixels (area) are dropped; they cannot
#: contribute a meaningful sample and dominate the loop on dense meshes.
_MIN_PIXEL_AREA = 0.5

#: Vertices this close to (or in front of) the near plane reject their triangle.
_NEAR_TOLERANCE = 0.999

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_view(mesh: MeshData, view: ViewSpec) -> ViewRender:
    """Rasterise ``mesh`` from ``view`` into a z-buffered G-buffer.

    Parameters
    ----------
    mesh:
        World-space triangle mesh.  Faces may be triangles or larger polygons
        (fan-triangulated on the fly); per-vertex normals are interpolated.
    view:
        Camera with world->view and view->clip matrices, near/far planes and
        output resolution.  Matrices use the column-vector convention
        ``clip = proj @ view @ vec4(world)``.

    Returns
    -------
    ViewRender
        ``depth`` is the StableProjectorz linear encoding
        ``(-z_view - near) / (far - near)`` clamped to ``[0, 1]``, with ``0.0``
        for uncovered pixels and for anything at/beyond the far plane.
        ``normals`` and ``world_pos`` are zero where a pixel is not covered.
        The camera is attached as ``_view`` for later normal encoding.
    """
    width = int(view.width)
    height = int(view.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"view dimensions must be positive, got {width}x{height}")
    if view.view is None or view.proj is None:
        raise ValueError("view.view and view.proj must be set before rendering")

    near = float(view.near)
    far = float(view.far)
    if not np.isfinite(near) or not np.isfinite(far) or far <= near:
        raise ValueError(f"invalid near/far planes: near={near!r}, far={far!r}")

    vertices, tris, vertex_normals = _mesh_arrays(mesh)

    # z-buffer stores the positive distance along the view axis (-z_view).
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    world_pos = np.zeros((height, width, 3), dtype=np.float64)
    normals = np.zeros((height, width, 3), dtype=np.float64)

    if tris.shape[0] > 0:
        _rasterise(
            vertices=vertices,
            tris=tris,
            vertex_normals=vertex_normals,
            view_matrix=np.asarray(view.view, dtype=np.float64),
            proj_matrix=np.asarray(view.proj, dtype=np.float64),
            width=width,
            height=height,
            near=near,
            far=far,
            zbuffer=zbuffer,
            world_pos=world_pos,
            normals=normals,
        )

    # Convert the raw distance buffer into the linear 0..1 encoding.  A pixel
    # on (or beyond) the far plane is not "covered": its depth is written as 0
    # exactly like an empty pixel.
    covered = np.isfinite(zbuffer) & (zbuffer > 0.0) & (zbuffer < far)
    depth = np.zeros((height, width), dtype=np.float64)
    depth01 = (zbuffer - near) / (far - near)
    np.clip(depth01, 0.0, 1.0, out=depth01)
    depth[covered] = depth01[covered]

    # Normalise interpolated normals; anything that cancelled out to zero is
    # left as zero so downstream code can spot it.
    lengths = np.linalg.norm(normals, axis=2)
    usable = covered & (lengths > 1e-8)
    normals[usable] /= lengths[usable, None]
    normals[~covered] = 0.0
    world_pos[~covered] = 0.0

    render = ViewRender(
        depth=np.ascontiguousarray(depth, dtype=np.float32),
        covered=covered,
        normals=np.ascontiguousarray(normals, dtype=np.float32),
        world_pos=np.ascontiguousarray(world_pos, dtype=np.float32),
    )
    try:  # informational, used by as_controlnet_normals(space="view")
        render._view = view  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - defensive, dataclass has __dict__
        pass
    return render


def as_controlnet_depth(
    render: ViewRender, contrast: float = 1.0
) -> "Image.Image":
    """Encode a render as an 8-bit greyscale depth ControlNet image.

    ``depth * 255`` is the plain linear ramp ControlNet was trained on and is
    the default (``contrast == 1.0``).  StableProjectorz's
    ``Depth_Contrast_Helper`` brightens near geometry by pushing the near range
    towards white; the monotonic curve used here is::

        d' = 1 - (1 - d) ** contrast

    which fixes both endpoints (``d=0 -> 0``, ``d=1 -> 1``), is strictly
    increasing for ``contrast > 0``, and lifts mid-tones for ``contrast > 1``
    (values below 1 darken them instead).  Non-finite input is treated as
    background.
    """
    from PIL import Image

    depth = np.asarray(render.depth, dtype=np.float64)
    depth = np.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0)
    depth = np.clip(depth, 0.0, 1.0)

    factor = float(contrast)
    if not np.isfinite(factor) or factor <= 0.0:
        factor = 1.0
    if factor != 1.0:
        depth = np.clip(1.0 - np.power(1.0 - depth, factor), 0.0, 1.0)

    return Image.fromarray(np.rint(depth * 255.0).astype(np.uint8))


def as_controlnet_normals(
    render: ViewRender,
    space: str = "view",
    *,
    view: ViewSpec | None = None,
) -> "Image.Image":
    """Encode a render's normals as an RGB ControlNet normal map.

    Channels follow the usual OpenGL-style encoding ``0.5 * (n + 1)``.  With
    ``space="view"`` (the default) normals are rotated by the camera's rotation
    part so the image is camera-relative, which is what A1111's normals
    ControlNet expects; ``space="world"`` leaves them in world space.  The
    camera is taken from the explicit ``view`` argument when given, otherwise
    from the ``_view`` recorded by :func:`render_view`.  If neither is
    available the normals are emitted unchanged rather than raising, so a
    hand-built :class:`ViewRender` still encodes.

    Uncovered pixels are painted :data:`NORMALS_BACKGROUND` (``(128, 128, 255)``).
    """
    from PIL import Image

    normals = np.asarray(render.normals, dtype=np.float64)
    if normals.ndim != 3 or normals.shape[2] != 3:
        raise ValueError(f"render.normals must be (H, W, 3), got {normals.shape}")

    covered = np.asarray(render.covered, dtype=bool)
    if covered.shape != normals.shape[:2]:
        raise ValueError(
            "render.covered must match the normals' spatial dimensions, "
            f"got {covered.shape} vs {normals.shape[:2]}"
        )

    mode = str(space).strip().lower()
    if mode in {"view", "camera"}:
        camera = view if view is not None else getattr(render, "_view", None)
        matrix = None if camera is None else getattr(camera, "view", None)
        if matrix is not None:
            rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
            normals = normals @ rotation.T
    elif mode != "world":
        raise ValueError(f"space must be 'view' or 'world', got {space!r}")

    encoded = np.empty_like(normals)
    encoded[..., 0] = 0.5 * (normals[..., 0] + 1.0)
    encoded[..., 1] = 0.5 * (normals[..., 1] + 1.0)
    encoded[..., 2] = 0.5 * (normals[..., 2] + 1.0)
    rgb = np.rint(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb[~covered] = np.asarray(NORMALS_BACKGROUND, dtype=np.uint8)

    return Image.fromarray(np.ascontiguousarray(rgb))


# ---------------------------------------------------------------------------
# Geometry preparation
# ---------------------------------------------------------------------------


def _triangle_indices(faces: np.ndarray) -> np.ndarray:
    """Return an ``(F, 3)`` int64 triangle list, fan-triangulating polygons.

    Faces with fewer than three corners carry no area and are dropped.  The
    caller is responsible for range-checking vertex indices.
    """
    face_array = np.asarray(faces)
    if face_array.ndim != 2 or face_array.shape[0] == 0 or face_array.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.int64)

    indices = face_array.astype(np.int64, copy=False)
    if indices.shape[1] == 3:
        return indices
    fans = [indices[:, [0, k, k + 1]] for k in range(1, indices.shape[1] - 1)]
    return np.concatenate(fans, axis=0)


def _mesh_arrays(
    mesh: MeshData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate mesh arrays, returning ``(vertices, triangles, normals)``.

    Out-of-range face indices are dropped (never wrapped, which would smear
    geometry across the model) and missing/mismatched normals are rebuilt from
    the faces with area weighting, keeping the rasteriser total.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"mesh.vertices must be (V, 3), got {vertices.shape}")

    triangles = _triangle_indices(mesh.faces)
    if triangles.shape[0] > 0:
        in_range = (
            (triangles >= 0).all(axis=1)
            & (triangles < vertices.shape[0]).all(axis=1)
        )
        triangles = triangles[in_range]

    normals = np.asarray(mesh.normals, dtype=np.float64)
    if normals.shape != vertices.shape:
        normals = _fallback_vertex_normals(vertices, triangles)

    return vertices, triangles, normals


def _fallback_vertex_normals(
    vertices: np.ndarray, triangles: np.ndarray
) -> np.ndarray:
    """Area-weighted vertex normals accumulated from ``triangles``."""
    normals = np.zeros_like(vertices)
    if triangles.shape[0] == 0:
        return normals

    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]
    face_normals = np.cross(p1 - p0, p2 - p0)
    # ``np.add.at`` accumulates the unnormalised cross products, whose length is
    # twice the triangle area, so this is automatically area weighted.
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, np.maximum(lengths, _TINY), out=normals, where=lengths > _TINY)
    return normals


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------


def _rasterise(
    *,
    vertices: np.ndarray,
    tris: np.ndarray,
    vertex_normals: np.ndarray,
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
    near: float,
    far: float,
    zbuffer: np.ndarray,
    world_pos: np.ndarray,
    normals: np.ndarray,
) -> None:
    """Rasterise every surviving triangle into the provided buffers in place."""
    # --- transform ---------------------------------------------------------
    ones = np.ones((vertices.shape[0], 1), dtype=np.float64)
    view_space = np.concatenate([vertices, ones], axis=1) @ view_matrix.T
    clip_space = view_space @ proj_matrix.T

    clip_w = clip_space[:, 3]
    safe_w = np.abs(clip_w) > _TINY
    ndc = np.zeros((vertices.shape[0], 3), dtype=np.float64)
    np.divide(
        clip_space[:, :3],
        clip_w[:, None],
        out=ndc,
        where=safe_w[:, None],
    )

    # NDC -> pixel-centre coordinates.  y is flipped because image rows grow
    # downwards while NDC y grows upwards.
    screen_x = ndc[:, 0] * (0.5 * width) + (0.5 * width - 0.5)
    screen_y = -ndc[:, 1] * (0.5 * height) + (0.5 * height - 0.5)

    tri_x = np.stack(
        (screen_x[tris[:, 0]], screen_x[tris[:, 1]], screen_x[tris[:, 2]]), axis=1
    )
    tri_y = np.stack(
        (screen_y[tris[:, 0]], screen_y[tris[:, 1]], screen_y[tris[:, 2]]), axis=1
    )
    # Positive view-space depth of each vertex.
    tri_depth = -np.stack(
        (
            view_space[tris[:, 0], 2],
            view_space[tris[:, 1], 2],
            view_space[tris[:, 2], 2],
        ),
        axis=1,
    )
    tri_w = np.stack((clip_w[tris[:, 0]], clip_w[tris[:, 1]], clip_w[tris[:, 2]]), axis=1)

    world_xyz = np.stack(
        (vertices[tris[:, 0]], vertices[tris[:, 1]], vertices[tris[:, 2]]), axis=1
    )
    normal_xyz = np.stack(
        (
            vertex_normals[tris[:, 0]],
            vertex_normals[tris[:, 1]],
            vertex_normals[tris[:, 2]],
        ),
        axis=1,
    )

    # --- vectorised triangle prepass --------------------------------------
    finite = (
        np.isfinite(tri_x).all(axis=1)
        & np.isfinite(tri_y).all(axis=1)
        & np.isfinite(tri_depth).all(axis=1)
        & np.isfinite(tri_w).all(axis=1)
    )
    in_front = (
        (tri_depth[:, 0] >= near * _NEAR_TOLERANCE)
        & (tri_depth[:, 1] >= near * _NEAR_TOLERANCE)
        & (tri_depth[:, 2] >= near * _NEAR_TOLERANCE)
        & (tri_w > _TINY).all(axis=1)
    )
    inside_far = tri_depth.min(axis=1) < far

    x0, x1 = tri_x[:, 0], tri_x[:, 1]
    x2 = tri_x[:, 2]
    y0, y1 = tri_y[:, 0], tri_y[:, 1]
    y2 = tri_y[:, 2]
    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    pixel_area = 0.5 * np.abs(area2)

    raw_width = tri_x.max(axis=1) - tri_x.min(axis=1) + 1.0
    raw_height = tri_y.max(axis=1) - tri_y.min(axis=1) + 1.0
    frame_pixels = float(width * height)
    sane_bbox = (raw_width * raw_height) <= _MAX_BBOX_FRACTION * frame_pixels

    # Clip the per-triangle bbox to the frame before rasterising.  The half
    # pixel pad keeps edge samples whose centres fall just outside the vertex
    # hull (they are rejected later by the barycentric test anyway).
    x_lo = np.clip(np.ceil(tri_x.min(axis=1) - 0.5), 0, width - 1).astype(np.int64)
    x_hi = np.clip(np.floor(tri_x.max(axis=1) + 0.5), 0, width - 1).astype(np.int64)
    y_lo = np.clip(np.ceil(tri_y.min(axis=1) - 0.5), 0, height - 1).astype(np.int64)
    y_hi = np.clip(np.floor(tri_y.max(axis=1) + 0.5), 0, height - 1).astype(np.int64)
    non_empty = (x_hi >= x_lo) & (y_hi >= y_lo)

    keep = (
        finite
        & in_front
        & inside_far
        & sane_bbox
        & non_empty
        & (pixel_area >= _MIN_PIXEL_AREA)
        & (np.abs(area2) > _TINY)
    )
    survivors = np.nonzero(keep)[0]
    if survivors.size == 0:
        return

    inv_w = 1.0 / np.where(np.abs(tri_w) > _TINY, tri_w, np.inf)

    # --- per-triangle rasterisation (vectorised over each bbox) ------------
    for index in survivors:
        xa = int(x_lo[index])
        xb = int(x_hi[index])
        ya = int(y_lo[index])
        yb = int(y_hi[index])

        px0, px1, px2 = tri_x[index]
        py0, py1, py2 = tri_y[index]
        z0, z1, z2 = tri_depth[index]
        iw0, iw1, iw2 = inv_w[index]
        area = area2[index]
        sign = 1.0 if area > 0.0 else -1.0

        # Edge functions E(a, b, P) = (b.x-a.x)(P.y-a.y) - (b.y-a.y)(P.x-a.x),
        # expressed as A*P.x + B*P.y + C so the bbox grid is one broadcast.
        a0, b0, c0 = _edge_coefficients(px1, py1, px2, py2)
        a1, b1, c1 = _edge_coefficients(px2, py2, px0, py0)
        a2, b2, c2 = _edge_coefficients(px0, py0, px1, py1)

        xs = np.arange(xa, xb + 1, dtype=np.float64)
        ys = np.arange(ya, yb + 1, dtype=np.float64)

        e0 = a0 * xs[None, :] + b0 * ys[:, None] + c0
        e1 = a1 * xs[None, :] + b1 * ys[:, None] + c1
        e2 = a2 * xs[None, :] + b2 * ys[:, None] + c2

        tolerance = abs(area) * 1e-9
        inside = (
            (sign * e0 >= -tolerance)
            & (sign * e1 >= -tolerance)
            & (sign * e2 >= -tolerance)
        )
        if not inside.any():
            continue

        # Perspective-correct depth: barycentric weights are e_i / area, and
        # the perspective divide weights each one by 1/w.  The normalisation
        # by ``area`` cancels, leaving e_i / w_i as the working weights.
        n0 = e0 * iw0
        n1 = e1 * iw1
        n2 = e2 * iw2
        denominator = n0 + n1 + n2
        # ``denominator`` has the same sign as the screen-space winding, so
        # compare its magnitude rather than assuming a positive orientation.
        usable = inside & (sign * denominator > _TINY)
        if not usable.any():
            continue

        depth_values = np.full(inside.shape, np.inf, dtype=np.float64)
        np.divide(
            n0 * z0 + n1 * z1 + n2 * z2,
            denominator,
            out=depth_values,
            where=usable,
        )

        block = zbuffer[ya : yb + 1, xa : xb + 1]
        closer = usable & (depth_values < block)
        if not closer.any():
            continue

        rows, cols = np.nonzero(closer)
        w0 = n0[rows, cols] / denominator[rows, cols]
        w1 = n1[rows, cols] / denominator[rows, cols]
        w2 = n2[rows, cols] / denominator[rows, cols]

        pixel_y = ya + rows
        pixel_x = xa + cols
        zbuffer[pixel_y, pixel_x] = w0 * z0 + w1 * z1 + w2 * z2
        world_pos[pixel_y, pixel_x] = (
            w0[:, None] * world_xyz[index, 0]
            + w1[:, None] * world_xyz[index, 1]
            + w2[:, None] * world_xyz[index, 2]
        )
        normals[pixel_y, pixel_x] = (
            w0[:, None] * normal_xyz[index, 0]
            + w1[:, None] * normal_xyz[index, 1]
            + w2[:, None] * normal_xyz[index, 2]
        )


def _edge_coefficients(
    ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float]:
    """Coefficients ``(A, B, C)`` of the edge function ``A*x + B*y + C``.

    The edge function is positive on the left of ``a -> b`` (in a y-down screen
    space that flips, which is why callers multiply by the triangle's signed
    winding).
    """
    return (ay - by), (bx - ax), (by - ay) * ax - (bx - ax) * ay
