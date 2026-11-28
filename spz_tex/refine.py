"""Iterative gap-filling ("refine") loop for a baked UV atlas.

A multi-view bake blends ``N`` independent guesses: every camera is generated
without seeing what the previous ones produced, so the result has a visible
view-direction seam and any surface no camera happened to face stays empty.
This module closes those holes *iteratively* instead:

1. bake the views produced so far;
2. work out which UV texels are still empty or low-confidence
   (:func:`find_gaps`);
3. aim a camera at the dominant cluster of those texels
   (:func:`plan_gap_view`) and build a mask of the region it needs to fix;
4. render the mesh *wearing the current atlas* from that camera, then ask the
   backend to inpaint the masked region with depth ControlNet conditioning
   (:func:`make_inpaint_request`);
5. rebake the returned art weighted **only into the gap texels**
   (``UvBaker.add(..., uv_mask=...)``);
6. repeat.

Every step is offline-testable: the module never imports :mod:`requests` and
only needs an object with ``generate(GenerationRequest)``.  Rendering the
"wearing the current atlas" image uses :mod:`spz_tex.preview` when that module
is importable at import time; otherwise a small point-splat shader built from
the baker's texel/world mapping is used, falling back to flat shading from the
:class:`~spz_tex.types.ViewRender` buffers when nothing else is available.

Design notes
------------
* The gap definition is deliberately simple and exact: a texel is *empty* when
  its accumulated weight is ``0`` and *low confidence* when its weight is
  below ``low_confidence_ratio * median(written weight)``.  Both fractions are
  relative to the UV-covered texel count, the same denominator
  :meth:`~spz_tex.project.UvBaker.coverage` uses.
* Cameras are chosen from the *direction* distribution of the gap texels, not
  from a fixed ring.  A coarse azimuth/elevation histogram finds the dominant
  lobe (which is robust when two opposite holes exist, unlike a vector mean),
  and the winner is validated by an actual render: a camera that sees less
  than :data:`MIN_VISIBLE_GAP` of the gap is rejected.
* A pass may only write inside the gap mask, so already-good texels keep their
  multi-view average.  The mask is also passed to ``baker.add`` as
  ``uv_mask``, i.e. the same restriction happens in atlas space.
* The loop is resumable: pass the same baker to a second :func:`refine` call
  and pass numbering continues from where the first call stopped.  It stops
  early after :data:`STOP_PATIENCE` consecutive passes that gain less than
  :data:`STOP_GAIN` of the covered texels (or as soon as no gap camera exists).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .artmask import art_subject_mask
from .camera import project_points
from .coverage import frame_view
from .project import UvBaker
from .renderer import as_controlnet_depth, render_view
from .types import GenerationRequest, MeshData, UvLayout, ViewRender, ViewSpec

try:  # optional: a dedicated textured preview renderer, if it exists
    from . import preview as _preview
except ImportError:  # pragma: no cover - normal state of the tree today
    _preview = None

__all__ = [
    "GapReport",
    "RefinePass",
    "find_gaps",
    "make_inpaint_request",
    "plan_gap_view",
    "refine",
]

#: A texel is low confidence when its weight is below this fraction of the
#: median *written* weight.  Matches StableProjectorz-ish "fringe" behaviour:
#: the border texels that only one grazing camera touched get refreshed.
LOW_CONFIDENCE_RATIO = 0.15

#: Minimum fraction of the gap texels a candidate camera must actually see
#: before it is accepted.  Below this the cluster is occluded/backfacing and
#: spending a diffusion pass on it cannot help.
MIN_VISIBLE_GAP = 0.02

#: A pass gaining less than this fraction of the UV-covered texels counts as
#: "no progress"; two in a row stop the loop.
STOP_GAIN = 0.005
STOP_PATIENCE = 2

#: Background of the init/current render.  Matches the default atlas
#: background (and ``FakeClient``'s notion of empty), so holes are obvious in
#: the inpaint init image and are not mistaken for painted leather.
RENDER_BACKGROUND: tuple[int, int, int] = (24, 24, 24)

#: Depth tolerance used when testing whether a gap texel is visible in a
#: candidate view.  Same 2 %-of-local-depth rule as the baker.
_DEPTH_TOLERANCE = 0.02

#: Barycentric/weights below this are treated as zero.
_TINY = 1e-12


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class GapReport:
    """How much of the UV atlas still needs work.

    Attributes
    ----------
    empty_fraction:
        Fraction of UV-covered texels whose accumulated weight is exactly 0.
    low_confidence_fraction:
        Fraction of UV-covered texels whose positive weight is below
        ``low_confidence_ratio * median`` of the written weights.
    total_texels:
        Number of UV-covered texels (the shared denominator).
    """

    empty_fraction: float
    low_confidence_fraction: float
    total_texels: int


@dataclass
class RefinePass:
    """One completed gap-fill iteration."""

    index: int
    gap: GapReport
    view: ViewSpec
    art: Image.Image
    gained_fraction: float
    seconds: float
    #: Texels that were empty before this pass and are written after it.
    #: Extra to the minimal API; defaults to 0 so constructing a pass by hand
    #: keeps working.
    gained_pixels: int = 0


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------


def _written_weights(baker: UvBaker) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(weight, covered, written)`` arrays for the covered region."""
    weight = baker.weight_map()
    covered = baker.uv_covered_mask()
    written = weight[covered & (weight > 0.0)]
    return weight, covered, written


def _gap_mask(baker: UvBaker, ratio: float = LOW_CONFIDENCE_RATIO) -> np.ndarray:
    """Return the empty + low-confidence texels as an ``(H, W)`` bool mask."""
    weight, covered, written = _written_weights(baker)
    gap = covered & (weight <= 0.0)
    if written.size:
        threshold = float(ratio) * float(np.median(written))
        if threshold > 0.0:
            gap |= covered & (weight > 0.0) & (weight < threshold)
    return gap


def find_gaps(
    baker: UvBaker, *, low_confidence_ratio: float = LOW_CONFIDENCE_RATIO
) -> GapReport:
    """Measure the empty and low-confidence parts of the atlas.

    Cheap (three whole-atlas reductions) and exact: an "empty" texel has
    ``weight == 0`` and the confidence threshold is
    ``low_confidence_ratio * median(weight over written texels)``.  Using the
    median of *written* weights (rather than of all covered texels) keeps the
    report meaningful when most of the atlas is still empty: a fresh baker
    reports 100 % empty and 0 % low confidence instead of a zero threshold.
    """
    weight, covered, written = _written_weights(baker)
    total = int(np.count_nonzero(covered))
    if total == 0:
        return GapReport(0.0, 0.0, 0)

    empty = weight[covered] <= 0.0
    empty_fraction = float(np.mean(empty))

    low_fraction = 0.0
    if written.size and float(low_confidence_ratio) > 0.0:
        threshold = float(low_confidence_ratio) * float(np.median(written))
        vals = weight[covered]
        low = (~empty) & (vals < threshold)
        low_fraction = float(np.count_nonzero(low)) / float(total)

    return GapReport(empty_fraction, low_fraction, total)


# ---------------------------------------------------------------------------
# Camera planning
# ---------------------------------------------------------------------------


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Normalise rows, dropping (near-)zero rows."""
    if vectors.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=1)
    keep = lengths > 1e-9
    return vectors[keep] / lengths[keep, None]


def _direction_clusters(
    dirs: np.ndarray, *, max_clusters: int = 4
) -> list[np.ndarray]:
    """Coarse histogram of unit directions, refined by a 30-degree cone mean.

    Binning first keeps this O(N) with no ``N x candidates`` matrix (which is
    what makes it usable on a 2k atlas where a gap can hold millions of
    texels).  Returns at most ``max_clusters`` well-separated unit directions,
    ordered by how many directions fell into the lobe.
    """
    dirs = _unit_rows(np.asarray(dirs, dtype=np.float64))
    if dirs.shape[0] == 0:
        return []

    azimuth_bins = 24
    elevation_bins = 7
    azimuth = np.arctan2(dirs[:, 0], dirs[:, 2])  # [-pi, pi], +z = 0
    elevation = np.arcsin(np.clip(dirs[:, 1], -1.0, 1.0))
    az_index = (
        ((azimuth + np.pi) / (2.0 * np.pi) * azimuth_bins).astype(np.int64)
        % azimuth_bins
    )
    el_index = np.clip(
        ((elevation + 0.5 * np.pi) / np.pi * elevation_bins).astype(np.int64),
        0,
        elevation_bins - 1,
    )
    cell = el_index * azimuth_bins + az_index
    counts = np.bincount(cell, minlength=azimuth_bins * elevation_bins)
    order = np.argsort(-counts)

    cone = float(np.cos(np.radians(30.0)))
    separation = float(np.cos(np.radians(15.0)))
    clusters: list[np.ndarray] = []
    for code in order[: max_clusters * 3]:
        if counts[code] == 0:
            break
        members = dirs[cell == code]
        seed = _unit_rows(members.mean(axis=0, keepdims=True))
        if seed.shape[0] == 0:
            continue
        seed = seed[0]
        inliers = dirs @ seed >= cone
        refined = _unit_rows(dirs[inliers].mean(axis=0, keepdims=True))
        if refined.shape[0] == 0:
            continue
        refined = refined[0]
        if any(float(refined @ existing) >= separation for existing in clusters):
            continue
        clusters.append(refined)
        if len(clusters) >= max_clusters:
            break
    return clusters


def _visible_mask(
    view: ViewSpec,
    render: ViewRender,
    positions: np.ndarray,
    tolerance: float = _DEPTH_TOLERANCE,
) -> np.ndarray:
    """Return which of ``positions`` are actually visible in ``render``.

    Applies the same three tests as the baker: in front of the camera, inside
    the image and agreeing with the render's depth buffer within the 2 %
    relative tolerance.  Used both to reject useless gap cameras and to build
    the view-space inpaint mask, so the two can never disagree.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if positions.shape[0] == 0:
        return np.zeros(0, dtype=bool)

    height, width = int(render.height), int(render.width)
    if height == 0 or width == 0:
        return np.zeros(positions.shape[0], dtype=bool)

    xy, depth = project_points(view, positions)
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    depth = depth.astype(np.float64)

    eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
    forward = np.asarray(view.target, dtype=np.float64).reshape(3) - eye
    forward /= max(float(np.linalg.norm(forward)), _TINY)
    along = (positions - eye[None, :]) @ forward

    inside = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0.0)
        & (x < width)
        & (y >= 0.0)
        & (y < height)
        & (along > 0.0)
    )
    keep = inside.copy()
    if not keep.any():
        return keep

    xi = np.clip(np.floor(x), 0.0, width - 1.0).astype(np.intp)
    yi = np.clip(np.floor(y), 0.0, height - 1.0).astype(np.intp)
    render_depth = np.asarray(render.depth, dtype=np.float64)[yi, xi]
    covered = np.asarray(render.covered, dtype=bool)[yi, xi]
    tol = float(tolerance) * np.maximum(render_depth, 0.05)
    keep &= covered & (np.abs(render_depth - depth) <= tol)
    return keep


def _visible_fraction(
    view: ViewSpec,
    render: ViewRender,
    positions: np.ndarray,
    tolerance: float = _DEPTH_TOLERANCE,
) -> float:
    """Fraction of ``positions`` visible in ``render`` (0.0 when empty)."""
    positions = np.asarray(positions).reshape(-1, 3)
    if positions.shape[0] == 0:
        return 0.0
    return float(np.count_nonzero(_visible_mask(view, render, positions, tolerance))) / (
        float(positions.shape[0])
    )


def plan_gap_view(
    baker: UvBaker,
    mesh: MeshData,
    layout: UvLayout,
    *,
    fov_y_deg: float = 40.0,
    res: int = 1024,
) -> ViewSpec | None:
    """Aim a camera at the largest cluster of gap texels.

    The gap texels are mapped back to world positions through the baker's
    exact texel -> surface mapping, converted to directions from the mesh
    centroid and clustered with :func:`_direction_clusters`.  The top
    directions are framed like any other pipeline camera
    (:func:`spz_tex.coverage.frame_view`) and validated by rendering: the
    first one that sees at least :data:`MIN_VISIBLE_GAP` of the gap texels is
    returned.

    Returns ``None`` when the atlas has no gaps, when no texel position can be
    recovered, or when every candidate camera fails the visibility test - the
    caller should then stop refining.  ``layout`` is currently only used for
    signature-compatibility with the rest of the pipeline (the baker already
    owns the mapping) but keeps call sites uniform.
    """
    del layout  # the baker was built from the same layout
    gap = _gap_mask(baker)
    if not gap.any():
        return None

    _indices, positions = baker.texel_positions(gap)
    if positions.shape[0] == 0:
        return None

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    centroid = vertices.mean(axis=0)
    directions = positions.astype(np.float64) - centroid[None, :]
    clusters = _direction_clusters(directions)
    if not clusters:
        return None

    width = int(res) if int(res) > 0 else 1024
    for direction in clusters[:3]:
        view = frame_view(
            mesh,
            centroid + direction,
            fov_y_deg=fov_y_deg,
            margin=1.15,
            width=width,
            height=width,
        )
        view.with_label("refine_gap")
        render = render_view(mesh, view)
        if _visible_fraction(view, render, positions) >= MIN_VISIBLE_GAP:
            return view
    return None


# ---------------------------------------------------------------------------
# Inpaint request
# ---------------------------------------------------------------------------


def _as_mask_image(mask: object, size: tuple[int, int]) -> Image.Image:
    """Normalise a mask (PIL/ndarray, bool/float/uint8) to ``L`` at ``size``."""
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"mask size must be positive, got {size}")

    if isinstance(mask, Image.Image):
        image = mask.convert("L")
    else:
        array = np.asarray(mask)
        if array.ndim != 2:
            raise ValueError(f"mask must be (H, W), got {array.shape}")
        if array.dtype == bool:
            array = array.astype(np.uint8) * 255
        elif np.issubdtype(array.dtype, np.floating):
            scale = 255.0 if float(array.max(initial=0.0)) <= 1.0 else 1.0
            array = np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array, "L")

    if image.size != (width, height):
        image = image.resize((width, height), Image.NEAREST)
    if not np.asarray(image).any():
        raise ValueError(
            "inpaint mask is empty: make_inpaint_request would send an all-black "
            "mask, which asks the backend to repaint nothing"
        )
    return image


def _flat_shade(render: ViewRender, view: ViewSpec) -> Image.Image:
    """Neutral lambert render of the G-buffer, used when no texture is usable."""
    height, width = int(render.height), int(render.width)
    covered = np.asarray(render.covered, dtype=bool)
    normals = np.asarray(render.normals, dtype=np.float64)

    eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
    forward = np.asarray(view.target, dtype=np.float64).reshape(3) - eye
    forward /= max(float(np.linalg.norm(forward)), _TINY)
    lambert = np.clip(-(normals @ forward), 0.0, 1.0)
    lambert = np.where(covered, lambert, 0.0)

    shade = 0.22 + 0.78 * lambert
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[...] = np.asarray(RENDER_BACKGROUND, dtype=np.uint8)
    lit = np.clip(np.rint(shade[..., None] * 235.0), 0, 255).astype(np.uint8)
    # A faint cool tint keeps the flat render from looking like black/white art.
    lit = (lit * np.array([0.92, 0.95, 1.0])).astype(np.uint8)
    rgb[covered] = lit[covered]
    return Image.fromarray(rgb, "RGB")


def _preview_shader() -> Callable[..., object] | None:
    """Return a textured preview callable from :mod:`spz_tex.preview`, if any."""
    if _preview is None:
        return None
    for name in (
        "render_textured",
        "shade_mesh",
        "render_atlas",
        "render_with_texture",
    ):
        candidate = getattr(_preview, name, None)
        if callable(candidate):
            return candidate
    return None


def _splat_textured(
    baker: UvBaker, atlas: Image.Image, view: ViewSpec, render: ViewRender
) -> Image.Image | None:
    """Render the atlas onto the mesh by splatting its texels from ``view``.

    Every written texel already has an exact world position (the baker knows
    it), so painting each one into a z-buffered screen pixel is a faithful
    "mesh wearing the current atlas" render with no new rasteriser.  It is
    also why the result matches the bake exactly: both use the same texel ->
    surface mapping.  Returns ``None`` when there is nothing to splat.
    """
    weight = baker.weight_map()
    written = weight > 0.0
    if not written.any():
        return None

    indices, positions = baker.texel_positions(written)
    if indices.size == 0:
        return None

    height, width = int(render.height), int(render.width)
    if height <= 0 or width <= 0:
        return None

    xy, depth = project_points(view, positions)
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    depth = depth.astype(np.float64)

    eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
    forward = np.asarray(view.target, dtype=np.float64).reshape(3) - eye
    forward /= max(float(np.linalg.norm(forward)), _TINY)
    along = (positions.astype(np.float64) - eye[None, :]) @ forward

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0.0)
        & (x < width)
        & (y >= 0.0)
        & (y < height)
        & (along > 0.0)
    )
    if not keep.any():
        return None

    xi = np.clip(np.floor(x), 0.0, width - 1.0).astype(np.intp)
    yi = np.clip(np.floor(y), 0.0, height - 1.0).astype(np.intp)

    size = int(baker.size)
    rows = indices.astype(np.int64) // size
    cols = indices.astype(np.int64) % size
    atlas_rgb = np.asarray(atlas.convert("RGB"))
    colours = atlas_rgb[rows, cols]

    # Painter's algorithm: far texels first, near texels last.  Duplicate
    # pixel writes therefore keep the closest surface, matching the render's
    # z-buffer instead of letting draw order decide.
    order = np.argsort(-depth[keep])
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[...] = np.asarray(RENDER_BACKGROUND, dtype=np.uint8)
    image[yi[keep][order], xi[keep][order]] = colours[keep][order]
    return Image.fromarray(image, "RGB")


def _shade_current(
    mesh: MeshData,
    layout: UvLayout,
    atlas: Image.Image,
    view: ViewSpec,
    render: ViewRender,
    baker: UvBaker,
) -> Image.Image:
    """Render the mesh wearing ``atlas``, preferring the optional preview module."""
    shader = _preview_shader()
    if shader is not None:
        # ``spz_tex.preview.render_textured(mesh, atlas, layout, view)`` is the
        # canonical signature; the other orders keep this working if a future
        # preview module names its parameters differently.
        attempts = (
            (mesh, atlas, layout, view),
            (mesh, layout, atlas, view),
            (mesh, view, atlas),
        )
        for args in attempts:
            try:
                result = shader(*args)
            except TypeError:
                continue
            except Exception:  # noqa: BLE001 - a preview bug must not stop refine
                break
            if isinstance(result, Image.Image):
                return result.convert("RGB")

    splatted = _splat_textured(baker, atlas, view, render)
    if splatted is not None:
        return splatted
    return _flat_shade(render, view)


def make_inpaint_request(
    gap_view: ViewSpec,
    render: ViewRender,
    current: Image.Image,
    mask: Image.Image,
    base: GenerationRequest,
    *,
    denoise: float = 0.75,
) -> GenerationRequest:
    """Build the img2img request that repaints one gap region.

    The request is ``base`` with the img2img fields filled in:

    * ``init_image`` - ``current`` (the mesh wearing the atlas, resized to the
      render); a fully black/blank image is replaced by a flat-shaded G-buffer
      render so the backend is never handed an empty init image;
    * ``mask`` - the init-image-space inpainting mask: white where the gap is,
      black elsewhere, carried on :attr:`~spz_tex.types.GenerationRequest.mask`
      so :func:`spz_tex.payload.build_img2img_payload` emits A1111's
      inpainting fields instead of a plain img2img body;
    * ``denoising_strength=denoise``;
    * a depth ControlNet unit rendered from the *same* view.

    Raises
    ------
    ValueError
        When ``mask`` is all black: sending it would ask for a no-op inpaint.
    """
    width, height = int(render.width), int(render.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"render has no pixels ({width}x{height})")

    init = current.convert("RGB") if current is not None else None
    if init is not None:
        if init.size != (width, height):
            init = init.resize((width, height), Image.LANCZOS)
        if int(np.asarray(init).max(initial=0)) <= 8:
            init = None
    if init is None:
        init = _flat_shade(render, gap_view)

    mask_image = _as_mask_image(mask, (width, height))
    return dataclasses.replace(
        base,
        width=width,
        height=height,
        init_image=init,
        denoising_strength=float(denoise),
        controlnet_image=as_controlnet_depth(render),
        label=f"{gap_view.label}_inpaint",
        mask=mask_image,
    )


# ---------------------------------------------------------------------------
# Refine loop
# ---------------------------------------------------------------------------


def _dilate_bool(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary dilation by a ``(2*px+1)`` square, scipy-free."""
    out = np.array(mask, dtype=bool, copy=True)
    for _ in range(max(0, int(px))):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]
        grown[1:, :-1] |= out[:-1, 1:]
        grown[:-1, 1:] |= out[1:, :-1]
        grown[:-1, :-1] |= out[1:, 1:]
        out = grown
    return out


def _mask_from_positions(
    view: ViewSpec,
    render: ViewRender,
    positions: np.ndarray,
    res: int,
    *,
    dilate_px: int | None = None,
) -> Image.Image | None:
    """Rasterise visible gap positions into a white-on-black inpaint mask."""
    if positions.shape[0] == 0:
        return None
    keep = _visible_mask(view, render, positions)
    if not keep.any():
        return None

    xy, _depth = project_points(view, positions[keep])
    width, height = int(render.width), int(render.height)
    xi = np.clip(np.floor(xy[:, 0].astype(np.float64)), 0, width - 1).astype(np.intp)
    yi = np.clip(np.floor(xy[:, 1].astype(np.float64)), 0, height - 1).astype(np.intp)
    canvas = np.zeros((height, width), dtype=bool)
    canvas[yi, xi] = True

    if dilate_px is None:
        dilate_px = max(2, int(res) // 128)
    canvas = _dilate_bool(canvas, int(dilate_px))
    if not canvas.any():
        return None
    return Image.fromarray((canvas.astype(np.uint8) * 255), "L")


def refine(
    baker: UvBaker,
    mesh: MeshData,
    layout: UvLayout,
    client: object,
    base_request: GenerationRequest,
    *,
    passes: int = 2,
    res: int = 1024,
    denoise: float = 0.75,
    progress: Callable[[RefinePass], None] | None = None,
) -> list[RefinePass]:
    """Run up to ``passes`` gap-filling iterations against ``client``.

    The baker is updated in place: after the call, ``baker.result()`` is the
    improved atlas.  Nothing is reset, so a second call resumes after the
    first one (pass indices continue through the ``_refine_passes_done``
    attribute).  The loop stops when

    * a pass gains less than :data:`STOP_GAIN` of the covered texels and the
      previous pass did too (:data:`STOP_PATIENCE`), or
    * no gap camera exists any more (:func:`plan_gap_view` returns ``None``),
    * ``passes`` iterations have run.

    Parameters
    ----------
    baker:
        Baker containing the views generated so far.  It should already have
        been baked (the loop works on the accumulated atlas, so an empty baker
        still works - the first camera is simply a whole-model view).
    mesh, layout:
        Geometry and UV layout the baker was built from (used for framing and
        for an optional preview shader).
    client:
        Anything with ``generate(GenerationRequest) -> GenerationResult``.
        Only ``result.images[0]`` is consumed.
    base_request:
        Prompt/steps/cfg/sampler/seed/ControlNet settings for every pass; the
        img2img and label fields are overwritten by
        :func:`make_inpaint_request`.
    passes:
        Maximum number of iterations.
    res:
        Render resolution for the gap camera (and therefore the mask and the
        backend request).
    denoise:
        img2img denoising strength for the inpainted region.
    progress:
        Optional callable invoked with each finished :class:`RefinePass`.

    Returns
    -------
    list[RefinePass]
        One record per completed pass, with the gap report *before* the pass,
        the camera, the returned art, the gained fraction/pixels and the wall
        time.  An empty list means there was nothing to refine.
    """
    results: list[RefinePass] = []
    start = int(getattr(baker, "_refine_passes_done", 0))
    low_gain_streak = 0
    total_passes = max(0, int(passes))

    for _step in range(total_passes):
        started = time.perf_counter()
        gap = find_gaps(baker)
        if gap.total_texels == 0:
            break
        gap_mask = _gap_mask(baker)
        if not gap_mask.any():
            break

        index = start + len(results) + 1
        view = plan_gap_view(baker, mesh, layout, res=res)
        if view is None:
            break
        view = view.with_label(f"refine{index:02d}")

        render = render_view(mesh, view)
        atlas = baker.result(background=RENDER_BACKGROUND, dilate_px=0)
        current = _shade_current(mesh, layout, atlas, view, render, baker)

        _gap_indices, gap_positions = baker.texel_positions(gap_mask)
        mask = _mask_from_positions(view, render, gap_positions, res)
        if mask is None:
            break

        request = make_inpaint_request(
            view, render, current, mask, base_request, denoise=denoise
        )
        result = client.generate(request)  # type: ignore[attr-defined]
        images = getattr(result, "images", None)
        if not images:
            raise RuntimeError(
                f"the backend returned no image for refine pass {index} "
                f"({view.label})"
            )
        art = images[0]

        # Never let the loop stamp diffusion backdrop into the atlas: the new
        # art may paint the conditioning lavender outside the subject.
        subject = art_subject_mask(art)
        newly = baker.add(
            view,
            render,
            art,
            2.0,
            art_mask=subject,
            uv_mask=gap_mask,
        )
        seconds = time.perf_counter() - started
        gained = float(newly) / float(gap.total_texels) if gap.total_texels else 0.0

        record = RefinePass(
            index=index,
            gap=gap,
            view=view,
            art=art,
            gained_fraction=gained,
            seconds=seconds,
            gained_pixels=int(newly),
        )
        results.append(record)
        if progress is not None:
            progress(record)

        low_gain_streak = low_gain_streak + 1 if gained < STOP_GAIN else 0
        if low_gain_streak >= STOP_PATIENCE:
            break

    baker._refine_passes_done = start + len(results)  # type: ignore[attr-defined]
    return results
