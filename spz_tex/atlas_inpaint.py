"""Atlas-space inpainting: repair bake holes and view seams in the texture itself.

Why atlas space
---------------
Every other refinement stage in this package works in *view* space: render the
mesh wearing the current atlas from some camera, ask Stable Diffusion to
inpaint the masked pixels, then project the answer back with
:meth:`spz_tex.project.UvBaker.add`.  That round trip is powerful but it pays
for a camera choice, a render, a depth ControlNet pass and a re-bake, and the
thing being repaired (an atlas hole or a dominance-boundary seam) is never more
than a few texels wide in the atlas.

This module fixes those defects where they live:

1. :func:`build_atlas_mask` reads the baker's weight / dominant-view maps and
   produces a single ``(H, W)`` boolean mask of texels that need painting:
   empty texels, low-confidence texels and (optionally) a band around view
   boundaries.
2. :func:`inpaint_atlas` tiles the atlas, sends only tiles that actually
   contain masked texels to the backend as img2img + inpainting requests, and
   composites the returned art back **only inside the mask**, with a feathered
   alpha over the tile overlap.

There is no ControlNet and no geometry here, on purpose.  The mask already says
exactly which texels are wrong; a depth map would only restate the UV layout,
and the atlas has no depth to condition on anyway.  The cost of that choice is
honest: an atlas hole carries no information about what the surface looks like,
so the model fills it from the prompt and the surrounding material.  On a
textured object that is usually what you want; on a large empty region it can
invent a scene (see the measured runs in the task report).

Definitions
-----------
Empty
    A UV-covered texel whose accumulated weight is exactly ``0``.  Same
    definition as :func:`spz_tex.refine.find_gaps`.

Low confidence
    A written texel whose weight is below
    ``low_confidence_ratio * median(written weight)``.  These are the grazing
    fringe texels that only one camera barely touched.

Seam band
    With ``include_seams``, the mask also covers texels adjacent to a texel
    dominated by a *different* view, grown by ``seam_band_px``.  This is the
    same pair test :func:`bench.rubric.seam_disagreement` measures (four
    horizontal/vertical neighbours, both written, different dominant view),
    recomputed locally so the library never imports the benchmark package.

Tile compositing
----------------
Each tile's contribution is weighted by a separable linear ramp that is ``1``
in the tile interior and fades across ``overlap`` pixels at every tile edge
(edges that land on the atlas border do not fade, so the atlas rim is never
left at zero weight).  Overlapping tiles therefore average smoothly and a
boundary between two very different generated tiles becomes a ramp instead of
a step.  Because the weights are normalised by their sum, a texel covered by a
single tile receives that tile's colour exactly, and texels outside the mask
are left byte-identical.

Two practical constraints are enforced rather than assumed:

* an all-black tile mask is never sent - empty tiles are skipped;
* an all-white tile mask is never sent - when a tile is entirely masked, a
  context ring is cleared on the tile edges that have a neighbouring tile.
  Those ring texels are interior to the neighbour, so they still get painted;
  only the outermost atlas rim can lose a couple of texels in that case.

The module is offline-testable: it needs only a client with
``generate(GenerationRequest) -> GenerationResult`` and never imports
``requests``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .types import GenerationRequest

if TYPE_CHECKING:  # pragma: no cover
    from .project import UvBaker

__all__ = [
    "AtlasInpaintReport",
    "build_atlas_mask",
    "inpaint_atlas",
]

#: A texel is low confidence when its weight is below this fraction of the
#: median *written* weight.  Matches :data:`spz_tex.refine.LOW_CONFIDENCE_RATIO`
#: so the two repair strategies agree on what "needs help" means.
LOW_CONFIDENCE_RATIO = 0.15

#: A tile with fewer masked texels than this is skipped.  One is enough: a
#: single masked texel is still a real defect, and the goal is only to avoid
#: paying a generation for a mask that asks for nothing (A1111 would treat an
#: all-black mask as a no-op).
MIN_TILE_MASK_PIXELS = 1

#: Smallest tile this module will request.  Below this there is no room for a
#: context ring, and the backend would see a tiny crop.
MIN_TILE = 8


@dataclass
class AtlasInpaintReport:
    """What one :func:`inpaint_atlas` call did.

    Attributes
    ----------
    tiles:
        Number of img2img requests actually sent (empty tiles are skipped).
    masked_fraction:
        Fraction of the whole atlas (``H * W``) that the input mask covers.
    filled_fraction:
        Fraction of the whole atlas that the returned image changed, i.e. mask
        texels that received a contribution from at least one tile.  It is
        ``0`` when nothing was sent and normally equals ``masked_fraction``.
    seconds:
        Wall time of the call, including generation and compositing.
    """

    tiles: int = 0
    masked_fraction: float = 0.0
    filled_fraction: float = 0.0
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# Mask construction
# ---------------------------------------------------------------------------


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary dilation by a ``(2*px+1)`` square (Chebyshev), scipy-free.

    Same operation as :func:`spz_tex.refine._dilate_bool`: one pass expands by
    one texel in all eight directions, so ``px`` passes give a square radius of
    ``px``.  Kept local rather than imported so the two modules stay
    independent.
    """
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


def _dominance_boundary(dominant: np.ndarray, written: np.ndarray) -> np.ndarray:
    """Mark every texel that shares an edge with a differently dominated texel.

    Mirrors the pair test in :func:`bench.rubric.seam_disagreement`: for each
    of the two pixel axes, adjacent pairs where both texels are written and
    their dominant view differs.  Both members of such a pair are marked, so
    the resulting band is symmetric around the boundary.
    """
    boundary = np.zeros_like(written, dtype=bool)

    both = written[:-1, :] & written[1:, :]
    differ = both & (dominant[:-1, :] != dominant[1:, :])
    boundary[:-1, :] |= differ
    boundary[1:, :] |= differ

    both = written[:, :-1] & written[:, 1:]
    differ = both & (dominant[:, :-1] != dominant[:, 1:])
    boundary[:, :-1] |= differ
    boundary[:, 1:] |= differ

    return boundary


def build_atlas_mask(
    baker: UvBaker,
    *,
    low_confidence_ratio: float = LOW_CONFIDENCE_RATIO,
    include_seams: bool = True,
    seam_band_px: int = 3,
    dilate_px: int = 8,
) -> np.ndarray:
    """Return the atlas texels that need repainting as an ``(H, W)`` bool mask.

    Parameters
    ----------
    baker:
        A :class:`spz_tex.project.UvBaker` (or any object exposing
        ``weight_map()``, ``dominant_view_map()`` and ``uv_covered_mask()``).
        It is only read.
    low_confidence_ratio:
        Threshold relative to the median written weight.  ``0`` disables the
        low-confidence term.  The empty term is always on: a texel with zero
        weight has no colour at all.
    include_seams:
        When true, add a band around written texels whose dominant view differs
        from an edge neighbour.
    seam_band_px:
        Radius (in texels) of the band grown from the dominance boundary.
    dilate_px:
        Grow the finished mask by this many texels so the backend sees
        surrounding material as context.  The growth is clamped to the UV
        footprint dilated by the same amount: the mask never leaks into the
        unpainted atlas background.

    Returns
    -------
    numpy.ndarray
        ``(H, W)`` ``bool``, ``True`` where a tile should be painted.  On a
        fresh baker (nothing written) this is the whole UV footprint plus
        ``dilate_px``; on a fully written atlas with no dominance boundary it
        is empty.

    Raises
    ------
    ValueError
        If the baker's three maps disagree on shape.
    """
    weight = np.asarray(baker.weight_map(), dtype=np.float64)
    covered = np.asarray(baker.uv_covered_mask(), dtype=bool)
    dominant = np.asarray(baker.dominant_view_map(), dtype=np.int64)

    if weight.ndim != 2 or weight.shape != covered.shape or weight.shape != dominant.shape:
        raise ValueError(
            "weight map, coverage mask and dominant view map disagree on shape: "
            f"{weight.shape}, {covered.shape}, {dominant.shape}"
        )
    if weight.size == 0:
        return np.zeros(weight.shape, dtype=bool)

    written = weight > 0.0

    # Empty texels are holes by definition; the covered test keeps the mask off
    # the atlas background, which has weight 0 but is not part of the model.
    mask = covered & ~written

    ratio = float(low_confidence_ratio)
    if ratio > 0.0 and written.any():
        threshold = ratio * float(np.median(weight[written]))
        if threshold > 0.0:
            mask |= covered & written & (weight < threshold)

    if include_seams and int(seam_band_px) > 0:
        boundary = _dominance_boundary(dominant, written)
        if boundary.any():
            mask |= _dilate(boundary, int(seam_band_px))

    if int(dilate_px) > 0:
        mask = _dilate(mask, int(dilate_px))
        # Clamp to the painted footprint grown by the same radius.  Without
        # this, a baker with a small UV island would have its whole atlas
        # background masked, every tile would look busy and the backend would
        # repaint the void.
        mask &= _dilate(covered, int(dilate_px))
    else:
        mask &= covered

    return mask


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------


def _axis_starts(length: int, size: int, stride: int) -> list[int]:
    """Tile start coordinates along one axis, last tile flush to the edge."""
    if length <= size:
        return [0]
    last = int(length) - int(size)
    stride = max(1, int(stride))
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def _tile_positions(
    width: int, height: int, tile: int, overlap: int
) -> list[tuple[int, int, int, int]]:
    """Return ``(x0, y0, tile_width, tile_height)`` in row-major order.

    Row-major (top-to-bottom, left-to-right) order makes the request sequence
    deterministic; the compositing itself is order independent because tiles
    are accumulated into float64 sums.
    """
    tile_w = min(int(tile), int(width))
    tile_h = min(int(tile), int(height))
    stride_x = max(1, tile_w - int(overlap))
    stride_y = max(1, tile_h - int(overlap))
    xs = _axis_starts(width, tile_w, stride_x)
    ys = _axis_starts(height, tile_h, stride_y)
    return [
        (x, y, tile_w, tile_h)
        for y in ys
        for x in xs
    ]


def _tile_feather(
    tile_w: int,
    tile_h: int,
    x0: int,
    y0: int,
    width: int,
    height: int,
    overlap: int,
) -> np.ndarray:
    """Separable linear alpha, ``1`` inside the tile, fading over the overlap.

    Edges that coincide with the atlas border do not fade: a border texel
    covered by a single tile must still receive full weight, otherwise the
    atlas rim would be left at its original colour.
    """
    ramp_x = np.ones(tile_w, dtype=np.float64)
    ramp_y = np.ones(tile_h, dtype=np.float64)

    fade_x = min(max(0, int(overlap)), tile_w // 2)
    if fade_x:
        values = (np.arange(fade_x, dtype=np.float64) + 1.0) / (fade_x + 1.0)
        if x0 > 0:
            ramp_x[:fade_x] *= values
        if x0 + tile_w < width:
            ramp_x[tile_w - fade_x :] *= values[::-1]

    fade_y = min(max(0, int(overlap)), tile_h // 2)
    if fade_y:
        values = (np.arange(fade_y, dtype=np.float64) + 1.0) / (fade_y + 1.0)
        if y0 > 0:
            ramp_y[:fade_y] *= values
        if y0 + tile_h < height:
            ramp_y[tile_h - fade_y :] *= values[::-1]

    return ramp_y[:, None] * ramp_x[None, :]


def _with_context_ring(
    mask_tile: np.ndarray,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
    overlap: int,
) -> np.ndarray:
    """Guarantee the request mask is not all white.

    A fully white mask leaves the backend no un-masked material to continue, so
    it is more likely to invent a scene.  When a tile is entirely masked, clear
    a ring of ``overlap // 2`` texels on every tile edge that has a neighbour
    (the atlas border keeps its mask, because there is nothing beyond it).  The
    neighbouring tile covers those ring texels in its own interior, so the
    final atlas still ends up painted; only the outermost rim can lose a few
    texels in the pathological "everything is masked" case.
    """
    out = np.array(mask_tile, dtype=bool, copy=True)
    if not out.all():
        return out

    ring = max(1, int(overlap) // 2)
    ring = min(ring, max(1, min(out.shape) // 2))
    if ring <= 0:  # pragma: no cover - ring is always >= 1
        return out

    if x0 > 0:
        out[:, :ring] = False
    if x0 + out.shape[1] < width:
        out[:, -ring:] = False
    if y0 > 0:
        out[:ring, :] = False
    if y0 + out.shape[0] < height:
        out[-ring:, :] = False

    if out.all():  # pragma: no cover - means no interior edge existed
        out[:1, :] = False
        out[-1:, :] = False
        out[:, :1] = False
        out[:, -1:] = False
    return out


# ---------------------------------------------------------------------------
# Inpainting
# ---------------------------------------------------------------------------


def inpaint_atlas(
    atlas: Image.Image,
    mask: np.ndarray,
    client,
    *,
    prompt: str,
    negative: str = "",
    tile: int = 512,
    overlap: int = 64,
    denoise: float = 0.9,
    steps: int = 24,
    cfg: float = 6.0,
    seed: int = 0,
    dilate_px: int = 8,
) -> tuple[Image.Image, AtlasInpaintReport]:
    """Repaint ``mask`` texels of ``atlas`` with tiled img2img inpainting.

    Parameters
    ----------
    atlas:
        Current texture.  Converted to RGB; its size defines the grid.
    mask:
        ``(H, W)`` bool (or 0/255) array, ``True`` = needs painting.  A 3-D
        array is rejected so a caller cannot accidentally pass RGB art.
    client:
        Anything with ``generate(GenerationRequest) -> GenerationResult``.
        Only ``result.images[0]`` is consumed.
    prompt, negative:
        Passed through unchanged to every tile.
    tile, overlap:
        Square request size and the width of the blend/context band between
        neighbouring tiles.  Tiles stride by ``tile - overlap`` and the last
        row/column is flush with the atlas edge.
    denoise:
        img2img denoising strength.  High (``0.9``) is right for holes: the
        masked pixels are usually the dark atlas background, and the payload
        builder injects latent noise there (``inpainting_fill = 2``).
    steps, cfg, seed:
        Sampler settings.  The same seed is used for every tile, so a run is
        reproducible.
    dilate_px:
        Growth applied to the **request** mask only, so each tile includes a
        ring of surrounding material as context.  The composite mask stays the
        caller's mask; pixels outside it are never written.

    Returns
    -------
    (PIL.Image.Image, AtlasInpaintReport)
        The new atlas and counters.  With no masked texels the input image is
        returned as a copy and no request is sent.

    Raises
    ------
    ValueError
        When the mask shape does not match the atlas.
    RuntimeError
        When the backend fails or returns no image; the message names the tile
        index and offset so a slow or rejected tile is identifiable.
    """
    started = time.perf_counter()

    image = atlas.convert("RGB")
    width, height = image.size
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2:
        raise ValueError(f"mask must be 2-D (H, W), got shape {mask_array.shape}")
    if mask_array.shape != (height, width):
        raise ValueError(
            f"mask shape {mask_array.shape} does not match atlas {(height, width)}"
        )
    wanted = mask_array.astype(bool)

    report = AtlasInpaintReport(
        masked_fraction=float(np.mean(wanted)) if wanted.size else 0.0
    )
    if not wanted.any():
        report.seconds = time.perf_counter() - started
        return image.copy(), report

    tile = max(MIN_TILE, int(tile))
    overlap = max(0, min(int(overlap), tile - 1))
    request_mask = _dilate(wanted, int(dilate_px))

    base = np.asarray(image, dtype=np.float32)
    colour_sum = np.zeros_like(base, dtype=np.float64)
    weight_sum = np.zeros((height, width), dtype=np.float64)

    positions = _tile_positions(width, height, tile, overlap)
    sent = 0
    for index, (x0, y0, tile_w, tile_h) in enumerate(positions):
        x1 = x0 + tile_w
        y1 = y0 + tile_h

        repaint = wanted[y0:y1, x0:x1]
        if int(np.count_nonzero(repaint)) < MIN_TILE_MASK_PIXELS:
            continue

        tile_request_mask = _with_context_ring(
            request_mask[y0:y1, x0:x1],
            x0=x0,
            y0=y0,
            width=width,
            height=height,
            overlap=overlap,
        )
        if not tile_request_mask.any():  # pragma: no cover - ring never eats all
            continue

        init_image = image.crop((x0, y0, x1, y1))
        mask_image = Image.fromarray(
            (tile_request_mask.astype(np.uint8) * 255), "L"
        )
        request = GenerationRequest(
            prompt=prompt,
            negative_prompt=negative,
            steps=int(steps),
            cfg_scale=float(cfg),
            seed=int(seed),
            width=tile_w,
            height=tile_h,
            init_image=init_image,
            denoising_strength=float(denoise),
            mask=mask_image,
            label=f"atlas_tile_{index:03d}",
        )

        try:
            result = client.generate(request)
        except Exception as exc:
            raise RuntimeError(
                f"atlas inpaint tile {index} at ({x0}, {y0}) "
                f"[{tile_w}x{tile_h}] failed: {exc}"
            ) from exc

        images = getattr(result, "images", None)
        if not images:
            raise RuntimeError(
                f"atlas inpaint tile {index} at ({x0}, {y0}) "
                f"[{tile_w}x{tile_h}] returned no image"
            )

        art = images[0].convert("RGB")
        if art.size != (tile_w, tile_h):
            art = art.resize((tile_w, tile_h), Image.LANCZOS)
        art_array = np.asarray(art, dtype=np.float64)

        feather = _tile_feather(
            tile_w, tile_h, x0, y0, width, height, overlap
        )
        # Composite only where the caller's mask is True.  The ring of context
        # sent to the backend is deliberately thrown away: it is there to make
        # the generation plausible, not to change texels that were already fine.
        alpha = feather * repaint
        colour_sum[y0:y1, x0:x1] += art_array * alpha[..., None]
        weight_sum[y0:y1, x0:x1] += alpha
        sent += 1

    out = base.copy()
    touched = weight_sum > 0.0
    if touched.any():
        out[touched] = colour_sum[touched] / weight_sum[touched][:, None]

    report.tiles = sent
    report.filled_fraction = (
        float(np.count_nonzero(wanted & touched)) / float(wanted.size)
        if wanted.size
        else 0.0
    )
    report.seconds = time.perf_counter() - started
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB"), report
