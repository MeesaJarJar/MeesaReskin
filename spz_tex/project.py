"""UV-space back-projection ("texture bake") for :class:`~spz_tex.types.MeshData`.

This module is the CPU/numpy port of StableProjectorz's projection stack:

* ``ProjectionShader.shader`` - one screen-space image is landed into the UV
  layout of the object; the fragment shader samples the generated art with the
  *screen-space* position of the fragment and weights it by the projection's
  visibility texture.
* ``MultiProjectionShader.shader`` - the same idea for up to six points of view
  in a single draw.  The important part is the accumulation at the end::

      o.colorSoFar += uvMask_vs_invisibility * screenArtColor;
      o.total_Mask_vs_Invisibility += uvMask_vs_invisibility;
      ...
      o.colorSoFar.rgb /= max(o.total_Mask_vs_Invisibility, 0.000001);

  i.e. several points of view contribute a *weighted average* instead of the
  familiar "last one wins".
* ``Objects_Renderer_MGR.cs`` - allocates the UV accumulation target, renders
  every projection into it (``ProjectorCameras_RenderHelper``), then runs
  ``AntiSeams_maybe`` which dilates the result by five texels so that bilinear
  filtering across UV island borders does not pick up the background.
* ``TextureTools/Dilation/TextureDilation.shader`` - the dilator itself: a
  background texel takes the mean colour of its written neighbours, repeated
  once per pixel of the requested radius.

Because we cannot rely on a GPU we invert the direction of the operation.  The
shader rasterises triangles into *screen* space and samples the art; we
rasterise the same triangles into *atlas* space and, for every covered texel,
recover the world-space position from the triangle's barycentric coordinates,
project it through the camera, and sample the art there.  Both directions visit
the same set of (texel, surface point) pairs, so the result is the same bake
that Unity produces, without a rasteriser that needs a swap chain.

Differences from the original, deliberately
-------------------------------------------
* **Weighted average, not sequential alpha blending.**  ``ProjectionShader``
  draws one POV at a time with ``Blend SrcAlpha OneMinusSrcAlpha, One One`` so
  earlier projections bleed through later ones and the visible result depends
  on draw order.  ``MultiProjectionShader`` already averages the POVs of one
  draw; we extend that to *all* views by keeping ``color_sum`` and
  ``weight_sum`` in floating point and dividing at the end.  The bake is
  therefore independent of the order in which :meth:`UvBaker.add` is called,
  which matters for a CLI where views are generated concurrently.
* **No screen-space inpaint mask, brush mask, tint opacity, HSV/contrast
  post-process or "wrong side" text.**  Those are interactive features of the
  editor; this module only performs the projection itself.  The per-view
  weight is StableProjectorz's facing term
  ``dot(normal, eye - position) ** facing_power``.
* **Winding-independent back-face rejection.**  The shaders cull with the
  *geometric* face normal.  An imported mesh may have inconsistent winding, so
  we only skip a triangle early when all three of its smooth vertex normals
  point away from the camera, and otherwise rely on the facing weight plus the
  depth test.  Correctness is unchanged; a mis-wound mesh can no longer lose
  half of its texture.

Texel / UV convention
---------------------
The atlas is addressed with ``layout.map_uv_image`` when the layout provides it
(:class:`spz_tex.geometry.AtlasUvLayout` does), so atlas texel ``(col, row)``
corresponds to image UV ``((col + 0.5) / size, (row + 0.5) / size)`` with row 0
at the top - exactly the texels the exported UVs sample.  For a bare
:class:`~spz_tex.types.UvLayout` that only offers ``map_uv``, its ``v`` is used
as the image row directly (row 0 = ``v = 0``, StableProjectorz's render-target
convention).

Performance
-----------
Rasterisation is vectorised over one triangle's bounding box at a time, so the
per-triangle python overhead is a handful of numpy calls: a 100k-triangle mesh
bakes in ~1 s at a 1024 atlas and a few seconds at 2048 on a laptop CPU (the
cost tracks how much of the atlas the UV layout occupies, not the triangle
count alone).  The atlas-space rasterisation is view independent and cached,
which saves ~15-20% per additional view of the same mesh; the dominant cost is
projecting, testing and accumulating each view's samples.  Above roughly 250k
triangles, or at 8k atlases with dense UDIM layouts, prefer decimating the mesh
or baking in tiles: cache memory grows with covered texels times UV overlap
(about 16 bytes per cached sample).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .harmonize import harmonize_view
from .types import MeshData, UvLayout, ViewRender, ViewSpec

try:  # pragma: no cover - exercised by the camera module being present
    from .camera import project_points as _camera_project_points
except ImportError:  # the baker stays importable while camera.py is in flight
    _camera_project_points = None


# Barycentric tolerance.  A sample is accepted when every barycentric weight is
# >= this value, so triangles share edge texels (with a tiny bias in favour of
# the first one drawn) instead of leaving one-texel holes along seams.
_BARY_EPS = -1e-6

#: How many samples are projected/accumulated in one go.  Only affects peak
#: memory, never the result.
_SAMPLE_CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# Camera projection
# ---------------------------------------------------------------------------


def _project_points(
    view: ViewSpec, world_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project world positions to continuous pixel coordinates and depth.

    ``world_pos`` is ``(N, 3)`` float.  Returns ``(xy, depth01)`` where ``xy`` is
    ``(N, 2)`` float32 pixel coordinates in :mod:`spz_tex.camera`'s convention
    (``0 .. width`` / ``0 .. height`` with pixel *centres* at ``col + 0.5``) and
    ``depth01`` is ``(N,)`` float32 linear depth matching
    :attr:`~spz_tex.types.ViewRender.depth`.

    The real implementation lives in :mod:`spz_tex.camera`; the fallback below
    mirrors that contract so the baker can be developed and tested before that
    module exists.  Both must agree for the depth test in :meth:`UvBaker.add`
    to line up with the renderer's depth buffer.
    """
    if _camera_project_points is not None:  # pragma: no cover - integration path
        return _camera_project_points(view, world_pos)
    return _project_points_reference(view, world_pos)


def _project_points_reference(
    view: ViewSpec, world_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation of :func:`_project_points` (matrix convention)."""
    if view.view is None or view.proj is None:
        raise ValueError("ViewSpec is missing view/proj matrices")
    pos = np.asarray(world_pos, dtype=np.float64).reshape(-1, 3)
    hom = np.concatenate([pos, np.ones((pos.shape[0], 1), dtype=np.float64)], axis=1)

    view_m = np.asarray(view.view, dtype=np.float64)
    proj_m = np.asarray(view.proj, dtype=np.float64)

    eye_space = hom @ view_m.T
    clip = eye_space @ proj_m.T
    w = clip[:, 3]
    inv_w = np.divide(
        1.0, w, out=np.full_like(w, np.nan), where=np.abs(w) > 1e-12
    )
    ndc = clip[:, :3] * inv_w[:, None]

    width = float(view.width)
    height = float(view.height)
    x = (ndc[:, 0] + 1.0) * 0.5 * width
    y = (1.0 - ndc[:, 1]) * 0.5 * height

    # ViewRender.depth is linear in world distance from the camera plane.
    forward_dist = -eye_space[:, 2]
    near = float(view.near)
    far = float(view.far)
    depth01 = np.clip(
        (forward_dist - near) / max(far - near, 1e-12), 0.0, 1.0
    )

    return (
        np.stack([x, y], axis=1).astype(np.float32),
        depth01.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Dilation
# ---------------------------------------------------------------------------


#: 8-neighbourhood offsets used by :func:`dilate_rgb`.  The shader's
#: ``search_square_9`` (cross-4 is cheaper but leaves diagonal pinholes at
#: island corners).
_DILATE_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Return ``a`` translated by ``(dy, dx)``, zero-filling the gaps."""
    out = np.zeros_like(a)
    h, w = a.shape[0], a.shape[1]
    if abs(dy) >= h or abs(dx) >= w:
        return out
    dst_y = slice(max(dy, 0), h + min(dy, 0))
    src_y = slice(max(-dy, 0), h + min(-dy, 0))
    dst_x = slice(max(dx, 0), w + min(dx, 0))
    src_x = slice(max(-dx, 0), w + min(-dx, 0))
    out[dst_y, dst_x] = a[src_y, src_x]
    return out


def dilate_rgb(
    image: np.ndarray, weight: np.ndarray, px: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Bleed written texels outwards into unwritten ones (UV seam fix).

    Implements StableProjectorz's ``TextureDilation.shader`` ``expand`` branch:
    every texel with ``weight == 0`` that touches a written texel takes the mean
    colour of its written 8-neighbours; that is repeated ``px`` times so the
    colour travels at most ``px`` texels.  Unlike the shader (one pass per
    frame) this function does the whole radius in one call.

    Parameters
    ----------
    image:
        ``(H, W, 3)`` array, ``uint8`` or floating point.  Values are *not*
        rescaled - an 8-bit image is returned in the 0..255 range as
        ``float32`` so the caller can decide how to round.
    weight:
        ``(H, W)`` array; a texel is considered written where it is ``> 0``.
        Used as the alpha/coverage mask of ``image``.
    px:
        Dilation radius in texels.  ``0`` (or less) returns copies unchanged.

    Returns
    -------
    ``(dilated_image, dilated_weight)`` as new ``float32`` arrays.  Filled
    texels receive the mean of their neighbours' weights, so the invariant
    ``weight > 0  <=>  texel was written or filled`` holds and the result can
    be dilated again.

    Notes
    -----
    The work is restricted to the bounding box of the written region grown by
    ``px``, so a mostly empty atlas costs almost nothing.  Complexities are
    ``O(px)`` passes of ``O(HW)`` shifts; no scipy, no per-pixel python loops.
    """
    img = np.array(image, dtype=np.float32, copy=True)
    wgt = np.array(weight, dtype=np.float32, copy=True)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {img.shape}")
    if wgt.shape != img.shape[:2]:
        raise ValueError(
            f"weight shape {wgt.shape} does not match image {img.shape[:2]}"
        )
    if px <= 0:
        return img, wgt

    filled = wgt > 0
    if not filled.any() or filled.all():
        return img, wgt

    height, width = filled.shape
    ys, xs = np.nonzero(filled)
    y0 = max(0, int(ys.min()) - px)
    y1 = min(height, int(ys.max()) + px + 1)
    x0 = max(0, int(xs.min()) - px)
    x1 = min(width, int(xs.max()) + px + 1)

    # Views into the full arrays: writes propagate without copying back.
    sub_img = img[y0:y1, x0:x1]
    sub_wgt = wgt[y0:y1, x0:x1]
    sub_filled = filled[y0:y1, x0:x1]

    for _ in range(int(px)):
        colour_sum = np.zeros_like(sub_img)
        weight_sum = np.zeros_like(sub_wgt)
        count = np.zeros_like(sub_wgt)
        for dy, dx in _DILATE_OFFSETS:
            neighbour = _shift(sub_filled, dy, dx)
            if not neighbour.any():
                continue
            neighbour_f = neighbour.astype(np.float32)
            colour_sum += _shift(sub_img, dy, dx) * neighbour_f[..., None]
            weight_sum += _shift(sub_wgt, dy, dx) * neighbour_f
            count += neighbour_f

        new = (~sub_filled) & (count > 0)
        if not new.any():
            break
        inv = 1.0 / count[new]
        sub_img[new] = colour_sum[new] * inv[:, None]
        sub_wgt[new] = weight_sum[new] * inv
        sub_filled |= new
        if sub_filled.all():
            break

    return img, wgt


# ---------------------------------------------------------------------------
# Art sampling
# ---------------------------------------------------------------------------


def _sample_bilinear(art: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly sample an ``(H, W, 3)`` float image at continuous pixel coords."""
    h, w = art.shape[0], art.shape[1]
    if h == 0 or w == 0:
        return np.zeros((x.shape[0], 3), dtype=np.float32)
    x = np.clip(x, 0.0, w - 1.0)
    y = np.clip(y, 0.0, h - 1.0)

    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]

    top = art[y0, x0] * (1.0 - fx) + art[y0, x1] * fx
    bottom = art[y1, x0] * (1.0 - fx) + art[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


# ---------------------------------------------------------------------------
# The baker
# ---------------------------------------------------------------------------


class UvBaker:
    """Accumulates projected art into a single square UV atlas.

    One instance is used for one mesh: create it from the mesh and its
    :class:`~spz_tex.types.UvLayout`, call :meth:`add` once per generated view,
    then call :meth:`result`.  The baker is stateful but not thread safe;
    accumulate views sequentially (the order does not affect the result).

    Parameters
    ----------
    mesh:
        Source geometry with per-vertex UVs (see
        :class:`~spz_tex.types.MeshData`).  It is not modified.
    layout:
        Mapping from the mesh's model UVs into atlas space.
    size:
        Atlas edge length in texels.  Texel ``(col, row)`` covers image UV
        ``[col/size, (col+1)/size] x [row/size, (row+1)/size]`` with row 0 at
        the top (see the module docstring).
    depth_tolerance:
        Relative depth tolerance for the visibility test: a back-projected
        sample is treated as occluded when the render's depth differs by more
        than ``depth_tolerance * max(render_depth, 0.05)``.  This is the port
        of the shader's depth-based visibility test and of ``ProjectionShader``'s
        manual back-face cull: without it, the far side of a model would steal
        texels from the near side.  ``0.02`` is StableProjectorz's "2% of local
        depth" rule; with a tightly framed camera (``near``/``far`` hugging the
        model, as :func:`spz_tex.coverage.frame_view` does) that works out to
        roughly ``0.004 .. 0.012`` in 0..1 depth units.
    sample_chunk:
        Number of samples projected per batch.  Memory knob only.
    raster_cache_samples:
        Upper bound on cached per-triangle rasterisation samples (about 16
        bytes each).  The atlas-space rasterisation does not depend on the
        camera, so keeping it saves roughly 15-20% on the second and later
        views.  Set to ``0`` to disable the cache when memory is tight.

    Notes
    -----
    The atlas buffer is ``float32``; ``color_sum`` holds
    ``sum(color * weight)`` and ``weight_sum`` holds ``sum(weight)`` per texel.
    That is what makes the multi-view blend order independent: see
    :meth:`result`.

    :meth:`add` accepts an optional ``art_mask`` (see
    :func:`spz_tex.artmask.art_subject_mask`).  Samples whose art pixel is
    backdrop are dropped exactly like samples that fail the depth/coverage
    test.  The number of samples rejected that way is accumulated in
    ``rejected_backdrop`` and, per call, in ``last_backdrop_rejected``;
    ``lit_samples`` / ``last_lit_samples`` count the samples that passed every
    other test first, so a percentage is simply
    ``100 * last_backdrop_rejected / last_lit_samples``.
    """

    def __init__(
        self,
        mesh: MeshData,
        layout: UvLayout,
        size: int = 2048,
        *,
        depth_tolerance: float = 0.02,
        sample_chunk: int = _SAMPLE_CHUNK,
        raster_cache_samples: int = 8_000_000,
    ) -> None:
        size = int(size)
        if size < 4:
            raise ValueError(f"atlas size must be >= 4, got {size}")
        if mesh.faces.size == 0:
            raise ValueError("mesh has no faces")

        self.mesh = mesh
        self.layout = layout
        self.size = size
        self.depth_tolerance = float(depth_tolerance)
        self._sample_chunk = max(1, int(sample_chunk))

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        uvs = np.asarray(mesh.uvs, dtype=np.float32)
        normals = np.asarray(mesh.normals, dtype=np.float32)
        if uvs.shape != (verts.shape[0], 2):
            raise ValueError(
                f"uvs must be ({verts.shape[0]}, 2), got {uvs.shape}"
            )
        if normals.shape != verts.shape:
            raise ValueError(
                f"normals must be {verts.shape}, got {normals.shape}"
            )

        # -- atlas-space rasterisation data (view independent) -------------
        # ``AtlasUvLayout`` exposes ``map_uv_image`` (V flipped, top-left
        # origin) precisely so the bake lands in the same texels as the UVs
        # that get exported.  Plain ``UvLayout`` implementations only provide
        # ``map_uv``; for those the returned V is used as an image row directly.
        mapper = getattr(layout, "map_uv_image", None) or layout.map_uv
        atlas_uv, _tile_index = mapper(uvs)
        atlas_uv = np.asarray(atlas_uv, dtype=np.float64)
        if atlas_uv.shape != (verts.shape[0], 2):
            raise ValueError(
                f"layout mapping must return ({verts.shape[0]}, 2) UVs, "
                f"got {atlas_uv.shape}"
            )
        self._atlas_uv = atlas_uv.astype(np.float32)

        self._tri_pos = verts[faces]                      # (F, 3, 3)
        tri_nrm = normals[faces]                          # (F, 3, 3)
        tri_nrm = tri_nrm / np.maximum(
            np.linalg.norm(tri_nrm, axis=2, keepdims=True), 1e-12
        )
        # Degenerate (zero-length) normals fall back to the geometric normal.
        geometric = np.cross(
            self._tri_pos[:, 1] - self._tri_pos[:, 0],
            self._tri_pos[:, 2] - self._tri_pos[:, 0],
        )
        geometric /= np.maximum(
            np.linalg.norm(geometric, axis=1, keepdims=True), 1e-12
        )
        flat_normals = np.linalg.norm(tri_nrm, axis=2) < 0.5
        tri_nrm[flat_normals] = np.broadcast_to(
            geometric[:, None, :], tri_nrm.shape
        )[flat_normals]
        self._tri_nrm = tri_nrm

        self._tri_px = atlas_uv[faces] * float(size)      # (F, 3, 2) float64
        extent = self._tri_px.max(axis=1) - self._tri_px.min(axis=1)
        lo = np.floor(self._tri_px.min(axis=1) - 0.5).astype(np.int64)
        hi = np.ceil(self._tri_px.max(axis=1) - 0.5).astype(np.int64)
        outside = ((hi < 0) | (lo > (size - 1))).any(axis=1)
        self._bbox_lo = np.clip(lo, 0, size - 1).astype(np.int32)
        self._bbox_hi = np.clip(hi, 0, size - 1).astype(np.int32)

        valid = ~outside
        valid &= extent.max(axis=1) >= 0.5          # < 0.5 px: invisible texel
        valid &= (self._bbox_hi >= self._bbox_lo).all(axis=1)
        self._raster_faces = np.nonzero(valid)[0]
        self._valid_mask = valid

        # -- accumulation buffers ------------------------------------------
        self._color_sum = np.zeros((size, size, 3), dtype=np.float32)
        self._weight_sum = np.zeros((size, size), dtype=np.float32)

        # -- per-view bookkeeping (see ``dominant_view_map``) --------------
        # Running maximum of a single view's contribution plus the index of
        # the :meth:`add` call that produced it.  Keeping the running max
        # costs one float32 and one int16 atlas instead of one float32 atlas
        # per view, which matters at 4k.  ``_pending_weight`` accumulates the
        # current call's contribution across sample batches; it is reset at
        # the start of every ``add``.
        self._dominant_weight = np.zeros((size, size), dtype=np.float32)
        self._dominant_index = np.full((size, size), -1, dtype=np.int16)
        self._pending_weight = np.zeros(size * size, dtype=np.float32)
        self._add_count = 0

        # -- art-mask statistics (see ``add``) -----------------------------
        self.lit_samples = 0
        self.rejected_backdrop = 0
        self.last_lit_samples = 0
        self.last_backdrop_rejected = 0
        #: Atlas texels the art mask blocked.  ``result`` only fills holes that
        #: would otherwise have received backdrop, never texels no camera saw.
        self._mask_rejected = np.zeros((size, size), dtype=bool)

        # -- caches --------------------------------------------------------
        self._samples: list[tuple[np.ndarray, np.ndarray] | None] = [
            None
        ] * faces.shape[0]
        self._cached_samples = 0
        self._raster_cache_samples = max(0, int(raster_cache_samples))
        self._uv_mask: np.ndarray | None = None

    # -- public API --------------------------------------------------------

    @property
    def face_count(self) -> int:
        """Number of mesh faces (including ones too small to rasterise)."""
        return int(self._valid_mask.shape[0])

    def add(
        self,
        view: ViewSpec,
        render: ViewRender,
        art: Image.Image,
        facing_power: float = 2.0,
        art_mask: np.ndarray | None = None,
        uv_mask: np.ndarray | None = None,
        harmonize: bool = False,
        harmonize_strength: float = 0.6,
    ) -> int:
        """Project one generated image into the atlas.

        For every texel covered by the mesh's UV layout this method

        1. recovers the texel's world position and smooth normal from its
           triangle (barycentric interpolation in UV space is exact);
        2. projects the position through ``view`` and rejects samples that
           fall outside the render, that land on the empty background
           (``render.covered``) or whose depth disagrees with the render's
           depth buffer by more than the configured tolerance;
        3. when ``art_mask`` is given, drops samples whose art pixel is the
           generated backdrop rather than a painted subject;
        4. weights the sample by ``dot(normal, unit(eye - position)) **
           facing_power``, the same facing term StableProjectorz uses, which
           makes grazing surfaces and far-side geometry contribute little;
        5. samples ``art`` bilinearly and adds ``color * weight`` /
           ``weight`` to the accumulation buffers.

        Parameters
        ----------
        view:
            Camera that produced ``render`` and ``art``.
        render:
            Geometry buffers of that camera; ``depth`` and ``covered`` are
            used for the visibility test.
        art:
            The generated image.  Any PIL mode is accepted and converted to
            RGB.  It may have a different resolution from ``render``; its
            pixel grid is assumed to cover the same frustum.
        facing_power:
            Exponent of the facing term.  ``2.0`` is StableProjectorz's
            default-ish falloff; ``0`` makes all visible samples equal weight.
        art_mask:
            Optional ``(H, W)`` bool mask in ``art`` pixel space, ``True``
            where the art is subject.  Typically
            :func:`spz_tex.artmask.art_subject_mask` applied to ``art``.  It is
            sampled at the same pixel coordinates as the colour; samples on
            ``False`` are rejected so diffusion backdrop never reaches the
            atlas.  Because the mask only *removes* samples it cannot invent
            texels: the existing seam dilation fills the borders it exposes.
        uv_mask:
            Optional ``(size, size)`` bool mask in *atlas* space, ``True``
            where this view may write.  The refine loop uses it so a gap-fill
            pass cannot repaint texels that are already well covered.  It
            composes with ``art_mask`` (a texel must pass both) and, like
            ``art_mask``, can only remove samples.  A flat ``(size * size,)``
            array is accepted as well.
        harmonize:
            When ``True``, the art is colour-matched to the atlas accumulated
            by the previous ``add`` calls *before* it is projected, using
            :func:`spz_tex.harmonize.harmonize_view`.  The reference is the
            atlas over this view's visible surface, so the first view (nothing
            written yet) and a view whose surface does not overlap anything
            already baked are passed through unchanged.  ``art_mask`` still
            decides which samples get written, and this view's own
            contribution is still weighted by the facing term, so the existing
            behaviour composes rather than being replaced.  ``False`` keeps
            the accumulation byte-identical to the pre-harmonisation baker.
        harmonize_strength:
            Blend factor in ``[0, 1]`` passed to
            :func:`spz_tex.harmonize.harmonize_view`; ``0.6`` corrects most of
            a view's drift without reducing legitimate variation to a single
            average colour.

        Returns
        -------
        Number of texels that were empty before this call and are written now.
        Re-adding a view increases its weight in the average rather than
        overwriting anything, so the count is a genuine "newly covered" figure.
        """
        if int(view.width) and int(view.height) and (
            int(view.width) != render.width or int(view.height) != render.height
        ):
            raise ValueError(
                f"view is {view.width}x{view.height} but render is "
                f"{render.width}x{render.height}"
            )

        rgb = np.asarray(art.convert("RGB"), dtype=np.float32) / 255.0
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"art must be an RGB image, got {rgb.shape}")

        mask: np.ndarray | None = None
        if art_mask is not None:
            mask = np.asarray(art_mask, dtype=bool)
            if mask.shape != rgb.shape[:2]:
                raise ValueError(
                    f"art_mask must be {rgb.shape[:2]}, got {mask.shape}"
                )

        allowed: np.ndarray | None = None
        if uv_mask is not None:
            allowed = np.asarray(uv_mask, dtype=bool)
            if allowed.shape == (self.size, self.size):
                allowed = allowed.reshape(-1)
            elif allowed.shape != (self.size * self.size,):
                raise ValueError(
                    f"uv_mask must be ({self.size}, {self.size}) or "
                    f"({self.size * self.size},), got {allowed.shape}"
                )

        if harmonize:
            art = self._harmonize_art(
                view, render, art, mask, float(harmonize_strength)
            )
            rgb = np.asarray(art.convert("RGB"), dtype=np.float32) / 255.0

        self.last_lit_samples = 0
        self.last_backdrop_rejected = 0
        self._pending_weight.fill(0.0)

        eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
        power = float(facing_power)

        # Cheap, winding-independent back-face cull: if all three smooth
        # normals point away from the eye, no part of the triangle can have a
        # positive facing weight.
        to_eye = eye[None, None, :] - self._tri_pos.astype(np.float64)
        facing = np.einsum("fij,fij->fi", self._tri_nrm, to_eye)
        candidates = self._raster_faces[
            facing[self._raster_faces].max(axis=1) > 0.0
        ]

        was_written = self._weight_sum > 0

        pending_idx: list[np.ndarray] = []
        pending_pos: list[np.ndarray] = []
        pending_nrm: list[np.ndarray] = []
        pending = 0

        for f in candidates:
            idx, bary = self._face_samples(int(f))
            if idx.size == 0:
                continue
            tri_pos = self._tri_pos[f]
            tri_nrm = self._tri_nrm[f]
            pending_idx.append(idx)
            pending_pos.append(bary @ tri_pos)
            pending_nrm.append(bary @ tri_nrm)
            pending += idx.size
            if pending >= self._sample_chunk:
                self._accumulate(
                    pending_idx,
                    pending_pos,
                    pending_nrm,
                    view,
                    render,
                    rgb,
                    eye,
                    power,
                    mask,
                    allowed,
                )
                pending_idx, pending_pos, pending_nrm, pending = [], [], [], 0

        if pending:
            self._accumulate(
                pending_idx,
                pending_pos,
                pending_nrm,
                view,
                render,
                rgb,
                eye,
                power,
                mask,
                allowed,
            )

        self._record_dominant()
        self._add_count += 1

        return int(np.count_nonzero((~was_written) & (self._weight_sum > 0)))

    def coverage(self) -> float:
        """Fraction of UV-covered atlas texels that received any weight.

        The denominator is the union of all triangles rasterised in atlas
        space (the same mask StableProjectorz renders into ``_uvChunks_RT``);
        the numerator is the texels written by :meth:`add` so far.  A single
        front view of a closed object therefore tops out around ``0.5``.
        """
        mask = self._ensure_uv_mask()
        total = int(np.count_nonzero(mask))
        if total == 0:
            return 0.0
        written = int(np.count_nonzero((self._weight_sum > 0) & mask))
        return written / total

    def weight_map(self) -> np.ndarray:
        """Return a copy of the accumulated weight per atlas texel.

        ``(size, size)`` float32.  A texel is unwritten exactly where the
        value is ``0``.  The refine loop uses this to find holes and
        low-confidence regions; :meth:`coverage` is the cheap scalar version
        that only looks at those two states.
        """
        return self._weight_sum.copy()

    def dominant_view_map(self) -> np.ndarray:
        """Return, per texel, which :meth:`add` call contributed most weight.

        ``(size, size)`` int16 with ``-1`` where no view wrote anything.  The
        index is the zero-based order of successful ``add`` calls (a call that
        wrote nothing still consumes its index), so it can be compared with a
        caller-side list of views.  Ties favour the earlier view, which keeps
        the map independent of nothing but the call order already required by
        the weighted average.
        """
        return self._dominant_index.copy()

    def uv_covered_mask(self) -> np.ndarray:
        """Return the UV-covered texels as an ``(size, size)`` bool mask.

        This is the denominator of :meth:`coverage`: texels reached by at
        least one triangle of the layout, whether or not any view has written
        them yet.
        """
        return self._ensure_uv_mask().copy()

    def texel_positions(
        self, texel_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recover the world-space surface point of each requested atlas texel.

        Parameters
        ----------
        texel_mask:
            ``(size, size)`` (or flat ``(size * size,)``) bool mask, or
            ``None`` for every UV-covered texel.  Texels that are not covered
            by the layout are ignored.

        Returns
        -------
        ``(flat_indices, positions)``: ``(N,)`` int32 flat atlas indices and
        ``(N, 3)`` float32 world positions, one entry per covered texel in the
        mask.  Shared island-border texels are reported once (the first
        triangle that rasterised them wins), so indices are unique.
        """
        if texel_mask is None:
            wanted = self._ensure_uv_mask().reshape(-1)
        else:
            wanted = np.asarray(texel_mask, dtype=bool)
            if wanted.shape == (self.size, self.size):
                wanted = wanted.reshape(-1)
            elif wanted.shape != (self.size * self.size,):
                raise ValueError(
                    f"texel_mask must be ({self.size}, {self.size}) or "
                    f"({self.size * self.size},), got {wanted.shape}"
                )

        seen = np.zeros(self.size * self.size, dtype=bool)
        indices: list[np.ndarray] = []
        positions: list[np.ndarray] = []
        for f in self._raster_faces:
            idx, bary = self._face_samples(int(f))
            if idx.size == 0:
                continue
            select = wanted[idx] & ~seen[idx]
            if not select.any():
                continue
            chosen = idx[select].astype(np.int64)
            seen[chosen] = True
            indices.append(idx[select])
            positions.append(bary[select] @ self._tri_pos[f])

        if not indices:
            return np.empty(0, dtype=np.int32), np.empty((0, 3), dtype=np.float32)
        return (
            np.concatenate(indices).astype(np.int32),
            np.concatenate(positions).astype(np.float32),
        )

    def world_positions(self, texel_mask: np.ndarray | None = None) -> np.ndarray:
        """Return only the positions from :meth:`texel_positions`."""
        return self.texel_positions(texel_mask)[1]

    def islands_coverage(self) -> np.ndarray:
        """Per-face diagnostic: fraction of each face's texels that got weight.

        Returns ``(F,)`` float32, one entry per mesh face, independent of UV
        island grouping (a face straddling islands still reports its own
        value).  This walks every face on each call - it is a debug aid, not
        part of the hot path.
        """
        out = np.zeros(self.face_count, dtype=np.float32)
        weight_flat = self._weight_sum.reshape(-1)
        for f in self._raster_faces:
            idx, _ = self._face_samples(int(f))
            if idx.size:
                out[f] = np.count_nonzero(weight_flat[idx]) / float(idx.size)
        return out

    def result(
        self, background: tuple[int, int, int] = (24, 24, 24), dilate_px: int = 5
    ) -> Image.Image:
        """Resolve the accumulated views into a finished RGB atlas.

        Texels with weight take ``color_sum / weight_sum`` - the weighted
        average over every view that saw them, which is what makes the bake
        order independent (``MultiProjectionShader`` averages the POVs of one
        draw the same way, but Unity then alpha-blends successive draws on top
        of each other).  Everything else is ``background``.

        The covered region is then dilated by ``dilate_px`` texels
        (StableProjectorz's ``AntiSeams_maybe``, 5 px) so that mip-mapping and
        bilinear filtering at island borders do not sample the background.
        When :meth:`add` rejected backdrop samples, any UV-interior holes they
        left behind are filled from the surrounding written texels (see
        :meth:`_fill_masked_holes`), so masking removes lavender without
        replacing it with black patches.
        """
        bg = np.asarray(background, dtype=np.float32) / 255.0
        if bg.shape != (3,):
            raise ValueError("background must be an (R, G, B) triple")

        weight = self._weight_sum
        inv = np.divide(
            1.0, weight, out=np.zeros_like(weight), where=weight > 0
        )
        averaged = self._color_sum * inv[..., None]
        rgb = np.where((weight > 0)[..., None], averaged, bg)
        image = np.clip(np.rint(rgb * 255.0), 0.0, 255.0)

        if dilate_px > 0:
            dilated, weight = dilate_rgb(image, weight, int(dilate_px))
            image = dilated
            if self.rejected_backdrop:
                # Backdrop rejection can leave whole patches unwritten inside
                # a UV island (the art simply had no subject there).  The 5 px
                # seam dilation above closes thin fringes; fill what is left
                # from the surrounding texels so masking cannot turn lavender
                # into black holes.
                image = self._fill_masked_holes(image, weight)

        return Image.fromarray(
            np.clip(np.rint(image), 0.0, 255.0).astype(np.uint8), "RGB"
        )

    def finalize_seams(self, *, iterations: int = 64, band_px: int = 3) -> None:
        """Remove the visible colour step at view boundaries, in place.

        The weighted average of overlapping views is smooth *within* each view
        but a view boundary can still carry a hard chromaticity step, because
        the two views were generated separately.  This method runs a
        Poisson-style relaxation on the accumulated atlas that is constrained
        to a band around dominance boundaries and leaves everything else
        untouched:

        1. A texel is a *boundary* texel when it is written and one of its 8
           neighbours is written by a different dominant view.
        2. The band is that boundary grown by ``band_px`` texels, clipped to
           the written region and to the UV layout's tile rectangle (so a band
           can never leak across a UDIM tile edge).
        3. Inside the band the atlas is solved so that its Laplacian matches a
           *guided* Laplacian of the current field: every within-view gradient
           is preserved, but the gradient that crosses a dominance boundary is
           zeroed.  The rest of the atlas is a fixed Dirichlet condition, so a
           flat step becomes a smooth ramp while the interior detail of each
           view is untouched.  (Matching the raw Laplacian instead would
           reproduce the input exactly - the step is itself a solution - which
           is why the cross-view term has to be removed.)

        Parameters
        ----------
        iterations:
            Jacobi sweeps.  ``64`` moves a three-texel band from a step to
            within a couple of 8-bit levels; ``0`` is a no-op.
        band_px:
            Half-width of the relaxed seam band in texels.  ``0`` is a no-op.
            Larger values hide wider blends but also touch more of each view.

        Notes
        -----
        * The cost is ``O(iterations * band texels)``: neighbour indices are
          gathered once per tile and every sweep is a handful of vectorised
          takes.  Nothing iterates over texels in Python.
        * Skips the work entirely when fewer than two views wrote anything.
        * Deterministic: plain Jacobi sweeps with a fixed update order and no
          randomness, so repeated calls on identical state agree byte for
          byte.
        * The weight map is left alone, so :meth:`coverage`,
          ``dominant_view_map`` and the 5 px seam dilation in :meth:`result`
          behave exactly as before.  Only ``color_sum`` of band texels is
          rewritten (``color_sum = field * weight``), which is what makes
          :meth:`result` return the relaxed field.
        * Safe to call more than once: the second pass relaxes an already
          smooth field, so it converges immediately without moving detail.
        """
        iterations = int(iterations)
        band_px = int(band_px)
        if iterations <= 0 or band_px <= 0:
            return

        dominant = self._dominant_index
        present = np.unique(dominant)
        if int(np.count_nonzero(present >= 0)) <= 1:
            return

        domain = self._weight_sum > 0.0
        if not domain.any():
            return

        inv = np.divide(
            1.0,
            self._weight_sum,
            out=np.zeros_like(self._weight_sum),
            where=domain,
        )
        field = self._color_sum * inv[..., None]

        for top, bottom, left, right in self._tile_rects():
            band = self._relax_band(
                field[top:bottom, left:right],
                dominant[top:bottom, left:right],
                domain[top:bottom, left:right],
                iterations,
                band_px,
            )
            if band is None:
                continue
            weight = self._weight_sum[top:bottom, left:right]
            colour = self._color_sum[top:bottom, left:right]
            tile_field = field[top:bottom, left:right]
            colour[band] = tile_field[band] * weight[band][:, None]

    def _relax_band(
        self,
        field: np.ndarray,
        dominant: np.ndarray,
        domain: np.ndarray,
        iterations: int,
        band_px: int,
    ) -> np.ndarray | None:
        """Relax one tile's seam band in place; return the band mask.

        ``field``, ``dominant`` and ``domain`` are views over the tile's slice
        of the full atlas, so writes to ``field`` are visible to the caller.
        ``None`` means the tile has no seam band.
        """
        boundary = np.zeros_like(domain)
        for dy, dx in _DILATE_OFFSETS:
            neighbour_domain = _shift(domain, dy, dx)
            neighbour_dominant = _shift(dominant, dy, dx)
            boundary |= domain & neighbour_domain & (dominant != neighbour_dominant)
        if not boundary.any():
            return None

        band = boundary
        for _ in range(band_px):
            grown = band.copy()
            for dy, dx in _DILATE_OFFSETS:
                grown |= _shift(band, dy, dx)
            band = grown
        band = band & domain
        if not band.any():
            return None

        height, width = domain.shape
        ys, xs = np.nonzero(band)
        offsets = ((0, 1), (0, -1), (1, 0), (-1, 0))
        neighbour_y = np.empty((ys.size, 4), dtype=np.int64)
        neighbour_x = np.empty((ys.size, 4), dtype=np.int64)
        neighbour_ok = np.empty((ys.size, 4), dtype=bool)
        for slot, (dy, dx) in enumerate(offsets):
            ny = ys + dy
            nx = xs + dx
            inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
            clamped_y = np.clip(ny, 0, height - 1)
            clamped_x = np.clip(nx, 0, width - 1)
            neighbour_y[:, slot] = clamped_y
            neighbour_x[:, slot] = clamped_x
            neighbour_ok[:, slot] = inside & domain[clamped_y, clamped_x]

        count = neighbour_ok.sum(axis=1)
        solvable = count > 0
        if not solvable.any():
            return None
        ys = ys[solvable]
        xs = xs[solvable]
        neighbour_y = neighbour_y[solvable]
        neighbour_x = neighbour_x[solvable]
        neighbour_ok = neighbour_ok[solvable]
        count = count[solvable].astype(np.float64)

        # ``source`` is the divergence of the *original* field, fixed for the
        # whole solve: n * g_i - sum(g_neighbours).  Computing it once turns
        # every sweep into one gather and one division.
        #
        # The gradient across the seam itself is deliberately zeroed here (a
        # neighbour dominated by another view contributes g_i instead of its
        # own colour).  Using the raw divergence would make the step an exact
        # fixed point of the iteration - the input field always satisfies
        # ``L f = L g`` - and nothing would change.  Zeroing only the
        # cross-view term leaves every within-view gradient intact, so the
        # solve keeps interior detail and turns the step into a ramp.
        original = field[ys, xs].astype(np.float64)
        cross = neighbour_ok & (
            dominant[neighbour_y, neighbour_x] != dominant[ys, xs][:, None]
        )
        seeded = np.where(
            cross[..., None], original[:, None, :], field[neighbour_y, neighbour_x]
        )
        neighbour_sum = (seeded * neighbour_ok[..., None]).sum(axis=1)
        source = count[:, None] * original - neighbour_sum

        values = original
        for _ in range(iterations):
            gathered = field[neighbour_y, neighbour_x] * neighbour_ok[..., None]
            values = (gathered.sum(axis=1) + source) / count[:, None]
            field[ys, xs] = values

        field[ys, xs] = np.clip(values, 0.0, 1.0)
        return band

    def _tile_rects(self) -> list[tuple[int, int, int, int]]:
        """Pixel bounds ``(top, bottom, left, right)`` of the layout's tiles.

        The same geometry as :func:`spz_tex.geometry._tile_pixel_rects`, kept
        local so the baker does not depend on an export helper.  A layout
        without tile information is treated as one tile covering the atlas.
        """
        whole = (0, self.size, 0, self.size)
        origin = getattr(self.layout, "tile_origin", None)
        grid = getattr(self.layout, "grid", None)
        if origin is None or grid is None:
            return [whole]
        try:
            columns, rows = int(grid[0]), int(grid[1])
            origins = np.asarray(origin, dtype=np.float64).reshape(-1, 2)
        except (TypeError, ValueError, IndexError):
            return [whole]
        if columns <= 0 or rows <= 0 or origins.size == 0:
            return [whole]

        rects: list[tuple[int, int, int, int]] = []
        for origin_u, origin_v in origins:
            left = round(origin_u * self.size)
            right = round((origin_u + 1.0 / columns) * self.size)
            top = round((1.0 - origin_v - 1.0 / rows) * self.size)
            bottom = round((1.0 - origin_v) * self.size)
            if not (
                0 <= left < right <= self.size and 0 <= top < bottom <= self.size
            ):
                return [whole]
            rects.append((top, bottom, left, right))
        return rects

    def _fill_masked_holes(self, image: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Fill texels the art mask blocked that no other view rewrote.

        Only texels recorded in ``_mask_rejected`` are considered, so a region
        no camera ever saw is left as the atlas background instead of being
        invented.  Operates on a coarse block grid (target ~256 cells per axis),
        where the remaining holes are only a few cells wide, then bilinearly
        upsamples the filled colours.  That keeps the cost tiny at 2k/4k
        atlases while giving a smooth, leather-coloured fill instead of a
        blocky nearest-neighbour smear.
        """
        mask = self._mask_rejected
        missing = mask & (weight <= 0)
        if not missing.any():
            return image

        block = max(1, self.size // 256)
        height, width = mask.shape
        coarse_h = max(1, height // block)
        coarse_w = max(1, width // block)
        crop_h, crop_w = coarse_h * block, coarse_w * block

        def blocks(array: np.ndarray) -> np.ndarray:
            cropped = array[:crop_h, :crop_w]
            shape = (coarse_h, block, coarse_w, block) + cropped.shape[2:]
            return cropped.reshape(shape)

        filled = weight > 0
        colour_sum = blocks(image * filled[..., None]).sum(axis=(1, 3))
        counts = blocks(filled).sum(axis=(1, 3)).astype(np.float64)
        coarse_mask = blocks(mask).any(axis=(1, 3))
        coarse_filled = counts > 0
        coarse_colour = np.where(
            coarse_filled[..., None],
            colour_sum / np.maximum(counts, 1.0)[..., None],
            0.0,
        )
        coarse_missing = coarse_mask & ~coarse_filled

        for _ in range(max(4, block * 12)):
            if not coarse_missing.any():
                break
            sums = np.zeros((coarse_h, coarse_w, 3), dtype=np.float64)
            neighbours = np.zeros((coarse_h, coarse_w), dtype=np.float64)
            for dy, dx in _DILATE_OFFSETS:
                nearby = _shift(coarse_filled, dy, dx)
                if not nearby.any():
                    continue
                nearby_f = nearby.astype(np.float64)
                sums += _shift(coarse_colour, dy, dx) * nearby_f[..., None]
                neighbours += nearby_f
            new = coarse_missing & (neighbours > 0)
            if not new.any():
                break
            coarse_colour[new] = sums[new] / neighbours[new, None]
            coarse_filled |= new
            coarse_missing &= ~new

        if not coarse_filled.any():  # pragma: no cover - impossible after bake
            return image

        coarse_image = np.clip(np.rint(coarse_colour), 0.0, 255.0).astype(np.uint8)
        upsampled = np.asarray(
            Image.fromarray(coarse_image, "RGB").resize(
                (crop_w, crop_h), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        output = np.array(image, dtype=np.float32, copy=True)
        fill = np.zeros(mask.shape, dtype=bool)
        fill[:crop_h, :crop_w] = missing[:crop_h, :crop_w]
        output[fill] = upsampled[fill]
        return output

    # -- internals ---------------------------------------------------------

    def _harmonize_art(
        self,
        view: ViewSpec,
        render: ViewRender,
        art: Image.Image,
        art_mask: np.ndarray | None,
        strength: float,
    ) -> Image.Image:
        """Colour-match one view's art against the atlas accumulated so far.

        Returns ``art`` itself when nothing has been written yet (the first
        view) or when this view's visible surface does not overlap the
        atlas.  Otherwise the reference is the current average colour of the
        atlas: ``color_sum / weight_sum`` where ``weight_sum > 0``.
        """
        weight = self._weight_sum
        if not np.any(weight > 0.0):
            return art

        inv = np.divide(
            1.0, weight, out=np.zeros_like(weight), where=weight > 0.0
        )
        atlas = np.clip(self._color_sum * inv[..., None], 0.0, 1.0)

        art_height = int(art.size[1])
        art_width = int(art.size[0])
        uv_map, valid = self._project_view_uv(
            view, render, art_height, art_width
        )
        if art_mask is not None:
            # Only pixels that will be allowed to write are a useful reference
            # population; the caller's mask is at art resolution already.
            valid &= np.asarray(art_mask, dtype=bool)

        return harmonize_view(
            art,
            atlas,
            weight,
            uv_map,
            valid,
            strength=strength,
        )

    def _project_view_uv(
        self, view: ViewSpec, render: ViewRender, art_height: int, art_width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map every visible art pixel to the atlas UV of the texel it hits.

        The bake already rasterises the mesh into atlas space; this is the
        reverse lookup for one view, used only to build the reference image
        for :func:`spz_tex.harmonize.harmonize_view`.  It reuses the cached
        per-face atlas samples, so it costs one projection per sample and no
        additional rasterisation.

        Returns ``(uv_map, valid)`` with ``uv_map`` an ``(H, W, 2)`` float32
        array of atlas-normalised coordinates (row 0 at the top, NaN where the
        pixel does not map to a visible written texel) and ``valid`` the
        matching boolean mask.  When several atlas texels compete for one art
        pixel the last face in mesh order wins, deterministically.
        """
        uv_map = np.full((art_height, art_width, 2), np.nan, dtype=np.float32)
        eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
        forward = np.asarray(view.target, dtype=np.float64) - eye
        forward /= max(float(np.linalg.norm(forward)), 1e-12)

        width = float(render.width)
        height = float(render.height)
        depth = np.asarray(render.depth, dtype=np.float32)
        covered = np.asarray(render.covered, dtype=bool)

        to_eye = eye[None, None, :] - self._tri_pos.astype(np.float64)
        facing = np.einsum("fij,fij->fi", self._tri_nrm, to_eye)
        candidates = self._raster_faces[
            facing[self._raster_faces].max(axis=1) > 0.0
        ]
        size = float(self.size)

        for f in candidates:
            idx, bary = self._face_samples(int(f))
            if idx.size == 0:
                continue
            pos = (bary @ self._tri_pos[int(f)]).astype(np.float64)
            nrm = bary @ self._tri_nrm[int(f)]
            nrm = nrm / np.maximum(
                np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12
            )

            xy, depth01 = _project_points(view, pos)
            x = xy[:, 0].astype(np.float64)
            y = xy[:, 1].astype(np.float64)
            depth01 = depth01.astype(np.float64)

            keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(depth01)
            keep &= (depth01 >= 0.0) & (depth01 <= 1.0)
            along = (pos - eye[None, :]) @ forward
            keep &= along > 0.0
            if not keep.any():
                continue

            xi = np.clip(np.floor(x), 0.0, width - 1.0).astype(np.intp)
            yi = np.clip(np.floor(y), 0.0, height - 1.0).astype(np.intp)
            keep &= (x >= 0.0) & (x < width) & (y >= 0.0) & (y < height)
            if not keep.any():
                continue
            render_depth = depth[yi, xi].astype(np.float64)
            covered_sample = covered[yi, xi]
            keep &= covered_sample
            tolerance = self.depth_tolerance * np.maximum(render_depth, 0.05)
            keep &= np.abs(render_depth - depth01) <= tolerance

            unit_dir = (eye[None, :] - pos) / np.maximum(
                np.linalg.norm(eye[None, :] - pos, axis=1, keepdims=True), 1e-12
            )
            sample_facing = np.einsum("ij,ij->i", nrm, unit_dir)
            keep &= sample_facing > 0.0
            if not keep.any():
                continue

            selected = np.nonzero(keep)[0]
            art_x = np.clip(
                np.floor(x[selected] * (art_width / width)).astype(np.intp),
                0,
                art_width - 1,
            )
            art_y = np.clip(
                np.floor(y[selected] * (art_height / height)).astype(np.intp),
                0,
                art_height - 1,
            )
            col = idx[selected] % self.size
            row = idx[selected] // self.size
            uv_map[art_y, art_x, 0] = (col + 0.5) / size
            uv_map[art_y, art_x, 1] = (row + 0.5) / size

        valid = np.isfinite(uv_map).all(axis=2)
        return uv_map, valid

    def _face_samples(self, face: int) -> tuple[np.ndarray, np.ndarray]:
        """Rasterise one triangle into atlas texels, using the cache."""
        cached = self._samples[face]
        if cached is not None:
            return cached
        idx, bary = self._raster_face(face)
        if idx.size:
            if (
                self._raster_cache_samples
                and self._cached_samples + idx.size <= self._raster_cache_samples
            ):
                self._samples[face] = (idx, bary)
                self._cached_samples += idx.size
        return idx, bary

    def _raster_face(self, face: int) -> tuple[np.ndarray, np.ndarray]:
        """Barycentric rasterisation of one triangle's atlas bounding box."""
        size = self.size
        lo = self._bbox_lo[face]
        hi = self._bbox_hi[face]
        xs = np.arange(lo[0], hi[0] + 1, dtype=np.float64) + 0.5
        ys = np.arange(lo[1], hi[1] + 1, dtype=np.float64) + 0.5
        if xs.size == 0 or ys.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, np.empty((0, 3), dtype=np.float32)

        gx, gy = np.meshgrid(xs, ys)  # (h, w), pixel-centre coordinates
        p = self._tri_px[face]
        den = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (
            p[2, 0] - p[1, 0]
        ) * (p[0, 1] - p[2, 1])
        if abs(den) < 1e-12:
            empty = np.empty(0, dtype=np.int32)
            return empty, np.empty((0, 3), dtype=np.float32)

        b0 = (
            (p[1, 1] - p[2, 1]) * (gx - p[2, 0])
            + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])
        ) / den
        b1 = (
            (p[2, 1] - p[0, 1]) * (gx - p[2, 0])
            + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])
        ) / den
        b2 = 1.0 - b0 - b1

        inside = (b0 >= _BARY_EPS) & (b1 >= _BARY_EPS) & (b2 >= _BARY_EPS)
        if not inside.any():
            empty = np.empty(0, dtype=np.int32)
            return empty, np.empty((0, 3), dtype=np.float32)

        rows, cols = np.nonzero(inside)
        flat = ((rows + lo[1]).astype(np.int64) * size + (cols + lo[0])).astype(
            np.int32
        )
        bary = np.stack(
            [b0[rows, cols], b1[rows, cols], b2[rows, cols]], axis=1
        ).astype(np.float32)
        return flat, bary

    def _accumulate(
        self,
        idx_list: list[np.ndarray],
        pos_list: list[np.ndarray],
        nrm_list: list[np.ndarray],
        view: ViewSpec,
        render: ViewRender,
        art: np.ndarray,
        eye: np.ndarray,
        power: float,
        art_mask: np.ndarray | None = None,
        uv_allowed: np.ndarray | None = None,
    ) -> None:
        """Project, test, weight and accumulate one batch of samples."""
        flat = np.concatenate(idx_list)
        pos = np.concatenate(pos_list).astype(np.float64)
        nrm = np.concatenate(nrm_list)
        nrm = nrm / np.maximum(
            np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12
        )

        forward = np.asarray(view.target, dtype=np.float64) - eye
        forward /= max(float(np.linalg.norm(forward)), 1e-12)

        xy, depth01 = _project_points(view, pos)
        x = xy[:, 0].astype(np.float64)
        y = xy[:, 1].astype(np.float64)
        depth01 = depth01.astype(np.float64)

        height = render.height
        width = render.width
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(depth01)
        x = np.where(finite, x, -1.0)
        y = np.where(finite, y, -1.0)
        depth01 = np.where(finite, depth01, -1.0)
        keep = (depth01 >= 0.0) & (depth01 <= 1.0)
        # camera.project_points clamps depth, so reject points behind the
        # camera explicitly (their projected pixel is mirrored and could
        # otherwise match an unrelated far-side depth).
        along = (pos - eye[None, :]) @ forward
        keep &= along > 0.0
        if not keep.any():
            return

        # Nearest-pixel lookup: the depth buffer is step-wise anyway and this
        # keeps the test fast and unambiguous.  Pixel centres sit at
        # ``col + 0.5``, so the containing pixel column is ``floor(x)``.
        xi = np.clip(np.floor(x), 0.0, width - 1.0).astype(np.intp)
        yi = np.clip(np.floor(y), 0.0, height - 1.0).astype(np.intp)
        in_image = (x >= 0.0) & (x < width) & (y >= 0.0) & (y < height)
        keep &= in_image
        if not keep.any():
            return

        render_depth = np.asarray(render.depth, dtype=np.float32)[yi, xi].astype(
            np.float64
        )
        covered = np.asarray(render.covered, dtype=bool)[yi, xi]
        keep &= covered
        tolerance = self.depth_tolerance * np.maximum(render_depth, 0.05)
        keep &= np.abs(render_depth - depth01) <= tolerance
        if not keep.any():
            return

        # Facing / alignment term (StableProjectorz's projection weight).
        to_eye = eye[None, :] - pos
        distance = np.linalg.norm(to_eye, axis=1, keepdims=True)
        unit_dir = to_eye / np.maximum(distance, 1e-12)
        facing = np.einsum("ij,ij->i", nrm, unit_dir)
        # ``np.clip(facing, 0, None) ** power`` would turn a back-facing sample
        # into weight 1 when power == 0 (0 ** 0 == 1), so mask explicitly.
        weight = np.zeros_like(facing)
        positive = facing > 0.0
        weight[positive] = facing[positive] ** power
        keep &= weight > 0.0
        if uv_allowed is not None:
            keep &= uv_allowed[flat]
        if not keep.any():
            return

        sel = np.nonzero(keep)[0]
        sx = x[sel] * (art.shape[1] / float(width)) - 0.5
        sy = y[sel] * (art.shape[0] / float(height)) - 0.5
        colour = _sample_bilinear(art, sx, sy)

        if art_mask is not None:
            # Nearest-ish (bilinear, thresholded) sample of the subject mask in
            # the same pixel space as the colour, so a texel is only written
            # when the art actually painted something there.
            mask_sample = _sample_bilinear(
                art_mask[:, :, None].astype(np.float32), sx, sy
            )[:, 0]
            accept = mask_sample >= 0.5
            self.lit_samples += int(sel.size)
            self.last_lit_samples += int(sel.size)
            rejected = int(np.count_nonzero(~accept))
            self.rejected_backdrop += rejected
            self.last_backdrop_rejected += rejected
            if rejected:
                self._mask_rejected.reshape(-1)[flat[sel[~accept]]] = True
            if rejected == sel.size:
                # Nothing in this batch came from the subject; the caller
                # decides whether that is worth warning about.
                return
            if rejected:
                sel = sel[accept]
                colour = colour[accept]

        w = weight[sel].astype(np.float64)
        flat_sel = flat[sel].astype(np.int64)
        n_texels = self.size * self.size
        weight_flat = self._weight_sum.reshape(-1)
        colour_flat = self._color_sum.reshape(-1, 3)

        # One float64 scratch buffer at a time keeps the peak at ~8 bytes per
        # atlas texel instead of four such buffers.
        counts = np.bincount(flat_sel, weights=w, minlength=n_texels)
        addition = counts.astype(np.float32)
        weight_flat += addition
        self._pending_weight += addition
        for channel in range(3):
            counts = np.bincount(
                flat_sel,
                weights=colour[:, channel].astype(np.float64) * w,
                minlength=n_texels,
            )
            colour_flat[:, channel] += counts.astype(np.float32)

    def _record_dominant(self) -> None:
        """Fold this ``add`` call's per-texel weight into the running maximum."""
        pending = self._pending_weight
        dominant = self._dominant_weight.reshape(-1)
        better = (pending > 0.0) & (pending > dominant)
        if not better.any():
            return
        dominant[better] = pending[better]
        self._dominant_index.reshape(-1)[better] = self._add_count

    def _ensure_uv_mask(self) -> np.ndarray:
        """Rasterise the whole UV layout once, for coverage denominators."""
        if self._uv_mask is not None:
            return self._uv_mask
        mask = np.zeros((self.size, self.size), dtype=bool)
        flat_mask = mask.reshape(-1)
        for f in self._raster_faces:
            idx, _ = self._face_samples(int(f))
            if idx.size:
                flat_mask[idx] = True
        self._uv_mask = mask
        return mask
