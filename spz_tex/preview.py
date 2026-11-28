"""Software texture previews: lit images of a textured mesh, no Blender.

The pipeline only ever produces *geometry* buffers (:func:`spz_tex.renderer.
render_view`) plus a packed UV atlas.  Checking the result normally means
opening a DCC application, which is a poor fit for a CLI.  This module turns the
same mesh, atlas and :class:`~spz_tex.types.UvLayout` into a plain lit image
using numpy and Pillow only.

Shape of the renderer
---------------------
:func:`~spz_tex.renderer.render_view` is reused verbatim for depth, coverage and
world-space normals, but it has no UV channel (its return type is a public data
contract, so it must not grow one).  The UVs are therefore interpolated in a
preview-local rasterisation pass that mirrors the renderer's triangle prepass and
perspective-correct barycentric weights exactly.  A pixel only receives a UV
when the same triangle also owns it in the geometry pass, and the pass uses
:meth:`UvLayout.map_uv_image` when the layout provides it -- the same mapping
:class:`~spz_tex.project.UvBaker` bakes with -- so texels line up with the
exported asset.

Shading is deliberately simple and matte: one fixed key light plus a
hemispheric sky/ground ambient term, evaluated in linear light and encoded back
to sRGB.  There is no specular term (the exported material is a rough
dielectric) and no shadow map.  The backdrop is a flat colour.

Everything is deterministic: no RNG, fixed light directions, fixed frame times.
A 512x512 view of a 20k-triangle mesh stays well under the interactive budget on
a laptop CPU because the UV pass runs the same vectorised per-triangle bbox
rasteriser as :mod:`spz_tex.renderer`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import renderer
from .coverage import frame_view
from .types import MeshData, UvLayout, ViewSpec

__all__ = [
    "contact_sheet",
    "render_orbit",
    "render_textured",
    "turntable",
]

#: Flat backdrop used by :func:`render_textured` unless the caller overrides it.
DEFAULT_BACKGROUND: tuple[int, int, int] = (28, 28, 28)

#: Fixed key light (world space, pointing *towards* the surface).  Upper front
#: left, matching the framing orbit's default azimuth.
_KEY_DIRECTION = np.array([-0.45, 0.62, 0.65], dtype=np.float64)
_KEY_DIRECTION /= np.linalg.norm(_KEY_DIRECTION)

#: Diffuse key intensity applied to ``max(dot(n, key), 0)``.
_KEY_INTENSITY = 0.55

#: Hemispheric ambient range (ground -> sky).
_AMBIENT_GROUND = 0.30
_AMBIENT_SKY = 0.52

_SRGB_TO_LINEAR_CUTOFF = 0.04045
_LINEAR_TO_SRGB_CUTOFF = 0.0031308


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_textured(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    view: ViewSpec,
    *,
    background: tuple[int, int, int] = DEFAULT_BACKGROUND,
    shade: bool = True,
) -> Image.Image:
    """Render ``mesh`` with ``atlas`` from ``view`` as a lit RGB image.

    Parameters
    ----------
    mesh:
        Normalised, per-vertex-UV mesh (see :func:`spz_tex.geometry.load_mesh`).
    atlas:
        Packed texture atlas matching ``layout``.  Converted to RGB if needed.
    layout:
        Mapping from the mesh's model UVs into the atlas.  ``map_uv_image`` is
        preferred when present, mirroring the baker's sampling convention.
    view:
        Camera with ``width``/``height`` set; use
        :func:`spz_tex.coverage.frame_view` or :func:`render_orbit` to build
        one that frames the whole model.
    background:
        Flat backdrop RGB colour for uncovered pixels.
    shade:
        When ``False`` the sampled atlas colour is written unlit, which is
        useful for inspecting UV orientation and seams.
    """
    if not isinstance(atlas, Image.Image):
        raise TypeError(f"atlas must be a PIL image, got {type(atlas)!r}")

    texture = np.asarray(atlas.convert("RGB"), dtype=np.float32)
    height, width = int(view.height), int(view.width)

    geometry = renderer.render_view(mesh, view)
    uv, uv_valid = _rasterise_atlas_uv(mesh, layout, view)
    uv = _fill_uv_holes(uv, uv_valid, geometry.covered)

    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, :] = np.asarray(background, dtype=np.uint8)

    rows, cols = np.nonzero(geometry.covered)
    if rows.size:
        u = uv[rows, cols, 0]
        v = uv[rows, cols, 1]
        colour = _sample_bilinear(texture, u, v)

        if shade:
            normals = np.asarray(geometry.normals, dtype=np.float64)[rows, cols]
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.divide(
                normals,
                np.maximum(lengths, 1e-12),
                out=np.zeros_like(normals),
                where=lengths > 1e-12,
            )
            colour = _shade(colour, normals)

        image[rows, cols] = np.clip(np.rint(colour), 0, 255).astype(np.uint8)

    return Image.fromarray(image, "RGB")


def render_orbit(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    *,
    n: int = 4,
    res: int = 512,
    elevation_deg: float = 12.0,
    fov_y_deg: float = 40.0,
    margin: float = 1.15,
) -> list[Image.Image]:
    """Render ``n`` evenly spaced azimuth views (a horizontal orbit).

    Every view is framed with :func:`spz_tex.coverage.frame_view`, so the model
    fits the square render with ``margin`` headroom at the given vertical field
    of view.  Elevation is clamped to the same +/-75 degree range the view
    planner uses so a Y-up camera never degenerates.
    """
    count = max(n, 1)
    size = max(res, 1)
    elevation = float(np.clip(elevation_deg, -75.0, 75.0))
    images: list[Image.Image] = []

    for index in range(count):
        azimuth = 360.0 * index / count
        direction = _sphere_direction(azimuth, elevation)
        view = frame_view(
            mesh,
            direction,
            fov_y_deg=fov_y_deg,
            margin=margin,
            width=size,
            height=size,
        )
        view.with_label(f"az{azimuth:03.0f}_el{elevation:+.0f}")
        images.append(render_textured(mesh, atlas, layout, view))

    return images


def contact_sheet(
    images: list[Image.Image],
    *,
    cols: int | None = None,
    labels: list[str] | None = None,
    gap: int = 6,
) -> Image.Image:
    """Arrange ``images`` in a labelled grid with a flat gutter.

    ``cols`` defaults to ``ceil(sqrt(count))``.  Cells are sized to the largest
    input image; the gap is only placed *between* cells (there is no outer
    border), so four 64 px images with a 6 px gap produce a 134x134 sheet.
    """
    frames = list(images)
    if not frames:
        raise ValueError("contact_sheet needs at least one image")

    gap = max(gap, 0)
    if cols is None:
        columns = max(1, math.ceil(math.sqrt(len(frames))))
    else:
        columns = max(cols, 1)
    rows = math.ceil(len(frames) / columns)

    cell_w = max(image.width for image in frames)
    cell_h = max(image.height for image in frames)
    sheet_w = columns * cell_w + (columns - 1) * gap
    sheet_h = rows * cell_h + (rows - 1) * gap

    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    name_list = list(labels) if labels is not None else []

    for index, frame in enumerate(frames):
        column = index % columns
        row = index // columns
        x = column * (cell_w + gap)
        y = row * (cell_h + gap)
        sheet.paste(frame.convert("RGB"), (x, y))

        if index < len(name_list):
            draw.text(
                (x + 4, y + 2),
                str(name_list[index]),
                fill=(235, 235, 235),
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )

    return sheet


def turntable(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    *,
    frames: int = 12,
    res: int = 480,
    duration_ms: int = 120,
    out_path: str | Path | None = None,
) -> Path | None:
    """Render an animated turntable GIF, or return ``None`` without a path.

    With ``out_path`` the orbit is written as a looping GIF (``loop=0``, one
    ``duration_ms`` frame per step, no frame optimisation so the frame count is
    exact) and the written path is returned.  Without a path nothing is
    rendered and ``None`` comes back.
    """
    if out_path is None:
        return None

    path = Path(out_path)
    if path.suffix == "":
        path = path.with_suffix(".gif")
    path.parent.mkdir(parents=True, exist_ok=True)

    images = render_orbit(mesh, atlas, layout, n=max(int(frames), 1), res=res)
    images[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=max(int(duration_ms), 1),
        loop=0,
        disposal=2,
        optimize=False,
    )
    return path


# ---------------------------------------------------------------------------
# UV rasterisation
# ---------------------------------------------------------------------------


def _closed_mesh_orientation(
    vertices: np.ndarray, triangles: np.ndarray
) -> float | None:
    """Return ``+1``/``-1`` for a closed oriented mesh, else ``None``.

    The sign follows the signed volume: ``+1`` means triangles are wound
    counter-clockwise seen from outside.  Only a watertight mesh with every
    edge shared by exactly two oppositely-directed corners qualifies; anything
    else returns ``None`` so the caller keeps both sides (open shells must show
    their interior).
    """
    if triangles.shape[0] < 4:
        return None

    faces = np.asarray(triangles, dtype=np.int64)
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    low = edges.min(axis=1)
    high = edges.max(axis=1)
    key = low * int(max(vertices.shape[0], 1)) + high
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)

    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    unique, counts = np.unique(sorted_key, return_counts=True)
    if unique.size != edges.shape[0] // 2 or not np.all(counts == 2):
        return None

    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    if np.any(np.add.reduceat(direction[order], starts) != 0):
        return None

    p0 = np.asarray(vertices, dtype=np.float64)[faces[:, 0]]
    p1 = np.asarray(vertices, dtype=np.float64)[faces[:, 1]]
    p2 = np.asarray(vertices, dtype=np.float64)[faces[:, 2]]
    volume = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) / 6.0
    if abs(volume) < 1e-12:
        return None
    return 1.0 if volume > 0.0 else -1.0


def _rasterise_atlas_uv(
    mesh: MeshData, layout: UvLayout, view: ViewSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate atlas image UVs per pixel, matching the baker's convention.

    Returns ``(atlas_uv, valid)`` where ``atlas_uv`` is ``(H, W, 2)`` float32 in
    top-left-origin image coordinates and ``valid`` marks pixels the local
    z-buffer resolved.  The local depth test mirrors :mod:`spz_tex.renderer`;
    the caller intersects ``valid`` with ``render_view``'s coverage so both
    passes agree on silhouettes.
    """
    height = int(view.height)
    width = int(view.width)
    atlas_uv = np.zeros((height, width, 2), dtype=np.float32)
    valid = np.zeros((height, width), dtype=bool)

    vertices, triangles, _ = renderer._mesh_arrays(mesh)
    if triangles.shape[0] == 0:
        return atlas_uv, valid

    mapper = getattr(layout, "map_uv_image", None) or layout.map_uv
    mapped, _tile = mapper(np.asarray(mesh.uvs, dtype=np.float64))
    mapped = np.asarray(mapped, dtype=np.float64).reshape(-1, 2)
    if mapped.shape[0] != vertices.shape[0]:
        raise ValueError(
            f"layout mapping returned {mapped.shape[0]} UVs for "
            f"{vertices.shape[0]} vertices"
        )

    view_matrix = np.asarray(view.view, dtype=np.float64)
    proj_matrix = np.asarray(view.proj, dtype=np.float64)
    near = float(view.near)
    far = float(view.far)

    ones = np.ones((vertices.shape[0], 1), dtype=np.float64)
    view_space = np.concatenate([vertices, ones], axis=1) @ view_matrix.T
    clip_space = view_space @ proj_matrix.T

    clip_w = clip_space[:, 3]
    safe_w = np.abs(clip_w) > renderer._TINY
    ndc = np.zeros((vertices.shape[0], 3), dtype=np.float64)
    np.divide(clip_space[:, :3], clip_w[:, None], out=ndc, where=safe_w[:, None])

    screen_x = ndc[:, 0] * (0.5 * width) + (0.5 * width - 0.5)
    screen_y = -ndc[:, 1] * (0.5 * height) + (0.5 * height - 0.5)

    tri_x = np.stack(
        (screen_x[triangles[:, 0]], screen_x[triangles[:, 1]], screen_x[triangles[:, 2]]),
        axis=1,
    )
    tri_y = np.stack(
        (screen_y[triangles[:, 0]], screen_y[triangles[:, 1]], screen_y[triangles[:, 2]]),
        axis=1,
    )
    tri_depth = -np.stack(
        (
            view_space[triangles[:, 0], 2],
            view_space[triangles[:, 1], 2],
            view_space[triangles[:, 2], 2],
        ),
        axis=1,
    )
    tri_w = np.stack(
        (clip_w[triangles[:, 0]], clip_w[triangles[:, 1]], clip_w[triangles[:, 2]]),
        axis=1,
    )
    tri_uv = np.stack(
        (
            mapped[triangles[:, 0]],
            mapped[triangles[:, 1]],
            mapped[triangles[:, 2]],
        ),
        axis=1,
    )

    finite = (
        np.isfinite(tri_x).all(axis=1)
        & np.isfinite(tri_y).all(axis=1)
        & np.isfinite(tri_depth).all(axis=1)
        & np.isfinite(tri_w).all(axis=1)
    )
    in_front = (
        (tri_depth[:, 0] >= near * renderer._NEAR_TOLERANCE)
        & (tri_depth[:, 1] >= near * renderer._NEAR_TOLERANCE)
        & (tri_depth[:, 2] >= near * renderer._NEAR_TOLERANCE)
        & (tri_w > renderer._TINY).all(axis=1)
    )
    inside_far = tri_depth.min(axis=1) < far

    x0, x1, x2 = tri_x[:, 0], tri_x[:, 1], tri_x[:, 2]
    y0, y1, y2 = tri_y[:, 0], tri_y[:, 1], tri_y[:, 2]
    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    pixel_area = 0.5 * np.abs(area2)

    raw_width = tri_x.max(axis=1) - tri_x.min(axis=1) + 1.0
    raw_height = tri_y.max(axis=1) - tri_y.min(axis=1) + 1.0
    sane_bbox = (raw_width * raw_height) <= (
        renderer._MAX_BBOX_FRACTION * float(width * height)
    )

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
        & (pixel_area >= renderer._MIN_PIXEL_AREA)
        & (np.abs(area2) > renderer._TINY)
    )
    # On a watertight, consistently wound mesh every back-facing triangle is
    # guaranteed to lose the z-test, so skipping them halves the pass without
    # changing a pixel.  Open shells fall through untouched.
    orientation = _closed_mesh_orientation(vertices, triangles)
    if orientation is not None:
        keep &= area2 * orientation < 0.0

    survivors = np.nonzero(keep)[0]
    if survivors.size == 0:
        return atlas_uv, valid

    inv_w = 1.0 / np.where(np.abs(tri_w) > renderer._TINY, tri_w, np.inf)
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)

    # Edge coefficients for all survivors at once; indexing them inside the
    # loop avoids three helper calls per triangle.
    coef0 = renderer._edge_coefficients(
        tri_x[:, 1], tri_y[:, 1], tri_x[:, 2], tri_y[:, 2]
    )
    coef1 = renderer._edge_coefficients(
        tri_x[:, 2], tri_y[:, 2], tri_x[:, 0], tri_y[:, 0]
    )
    coef2 = renderer._edge_coefficients(
        tri_x[:, 0], tri_y[:, 0], tri_x[:, 1], tri_y[:, 1]
    )
    ea0, eb0, ec0 = coef0
    ea1, eb1, ec1 = coef1
    ea2, eb2, ec2 = coef2

    for index in survivors:
        xa = int(x_lo[index])
        xb = int(x_hi[index])
        ya = int(y_lo[index])
        yb = int(y_hi[index])

        z0, z1, z2 = tri_depth[index]
        iw0, iw1, iw2 = inv_w[index]
        area = area2[index]
        sign = 1.0 if area > 0.0 else -1.0

        a0, b0, c0 = ea0[index], eb0[index], ec0[index]
        a1, b1, c1 = ea1[index], eb1[index], ec1[index]
        a2, b2, c2 = ea2[index], eb2[index], ec2[index]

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

        # Only the covered samples need barycentrics/depth.  Working on the
        # selected pixels (instead of the whole bbox) is what keeps dense
        # meshes comfortably interactive.
        rows, cols = np.nonzero(inside)
        n0 = e0[rows, cols] * iw0
        n1 = e1[rows, cols] * iw1
        n2 = e2[rows, cols] * iw2
        denominator = n0 + n1 + n2
        usable = sign * denominator > renderer._TINY
        if not usable.any():
            continue

        rows = rows[usable]
        cols = cols[usable]
        denominator = denominator[usable]
        n0 = n0[usable]
        n1 = n1[usable]
        n2 = n2[usable]

        depth_values = (n0 * z0 + n1 * z1 + n2 * z2) / denominator
        closer = depth_values < zbuffer[ya + rows, xa + cols]
        if not closer.any():
            continue

        rows = rows[closer]
        cols = cols[closer]
        denominator = denominator[closer]

        w0 = n0[closer] / denominator
        w1 = n1[closer] / denominator
        w2 = n2[closer] / denominator

        pixel_y = ya + rows
        pixel_x = xa + cols
        zbuffer[pixel_y, pixel_x] = w0 * z0 + w1 * z1 + w2 * z2
        atlas_uv[pixel_y, pixel_x] = (
            w0[:, None] * tri_uv[index, 0]
            + w1[:, None] * tri_uv[index, 1]
            + w2[:, None] * tri_uv[index, 2]
        )
        valid[pixel_y, pixel_x] = True

    return atlas_uv, valid


def _shift(
    array: np.ndarray, dy: int, dx: int, fill: float | bool
) -> np.ndarray:
    """Translate ``array`` by ``(dy, dx)`` pixels, padding with ``fill``."""
    height, width = array.shape[:2]
    out = np.full_like(array, fill)
    src_y = slice(max(0, -dy), height - max(0, dy))
    dst_y = slice(max(0, dy), height - max(0, -dy))
    src_x = slice(max(0, -dx), width - max(0, dx))
    dst_x = slice(max(0, dx), width - max(0, -dx))
    out[dst_y, dst_x] = array[src_y, src_x]
    return out


def _fill_uv_holes(
    atlas_uv: np.ndarray, valid: np.ndarray, covered: np.ndarray
) -> np.ndarray:
    """Copy UVs into covered pixels the local pass missed (silhouette pin-holes).

    The two rasterisers run identical arithmetic, so this is normally a no-op;
    it only repairs the odd pixel where float ordering at a shared edge let the
    geometry pass win but not the UV pass.  Nearest-neighbour copying keeps the
    texture continuous instead of punching a background-coloured hole.
    """
    valid = np.asarray(valid, dtype=bool) & np.asarray(covered, dtype=bool)
    missing = np.asarray(covered, dtype=bool) & ~valid
    if not missing.any():
        return atlas_uv

    uv = atlas_uv.copy()
    known = valid.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        if not missing.any():
            break
        neighbour_uv = _shift(uv, dy, dx, 0.0)
        neighbour_ok = _shift(known, dy, dx, False)
        take = missing & ~known & neighbour_ok
        if take.any():
            uv[take] = neighbour_uv[take]
            known[take] = True

    return uv


# ---------------------------------------------------------------------------
# Sampling and shading
# ---------------------------------------------------------------------------


def _sample_bilinear(
    texture: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Bilinearly sample ``(H, W, 3)`` at image UV ``(u, v)`` with clamp edges.

    ``u``/``v`` are top-left-origin normalised image coordinates, exactly what
    :meth:`~spz_tex.geometry.AtlasUvLayout.map_uv_image` returns.  A UV at a
    texel centre maps to that texel; coordinates outside the atlas clamp to the
    edge texel (clamp-to-edge), so no wrap-around seam is introduced.
    """
    height, width = texture.shape[0], texture.shape[1]
    x = np.clip(u * width - 0.5, 0.0, width - 1.0)
    y = np.clip(v * height - 0.5, 0.0, height - 1.0)

    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[:, None].astype(np.float32)
    fy = (y - y0)[:, None].astype(np.float32)

    top = texture[y0, x0] * (1.0 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1.0 - fx) + texture[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def _shade(colour: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Lambert key + hemispheric ambient, evaluated in linear light."""
    lambert = np.clip(normals @ _KEY_DIRECTION, 0.0, 1.0)
    up = 0.5 + 0.5 * normals[:, 1]
    ambient = _AMBIENT_GROUND + (_AMBIENT_SKY - _AMBIENT_GROUND) * up
    factor = ambient + _KEY_INTENSITY * lambert

    linear = _srgb_to_linear(colour / 255.0)
    lit = np.clip(linear * factor[:, None], 0.0, 1.0)
    return _linear_to_srgb(lit) * 255.0


def _srgb_to_linear(values: np.ndarray) -> np.ndarray:
    return np.where(
        values <= _SRGB_TO_LINEAR_CUTOFF,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    )


def _linear_to_srgb(values: np.ndarray) -> np.ndarray:
    return np.where(
        values <= _LINEAR_TO_SRGB_CUTOFF,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def _sphere_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit Y-up direction for an azimuth/elevation pair in degrees."""
    azimuth = np.radians(float(azimuth_deg))
    elevation = np.radians(float(elevation_deg))
    cos_elevation = float(np.cos(elevation))
    return np.array(
        [
            np.sin(azimuth) * cos_elevation,
            np.sin(elevation),
            np.cos(azimuth) * cos_elevation,
        ],
        dtype=np.float64,
    )
