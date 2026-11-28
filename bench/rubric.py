"""Shading-invariant quality metrics for a finished spz-tex bake.

Why not mean RGB across views
-----------------------------
A turf war between "bright" and "dark" is not a texture quality problem.  Two
atlases baked from the same material under different view sets differ in mean
RGB almost entirely because of *how much light* each preview pass happened to
put on the surface, not because one is more consistent.  The metrics here try
to answer the questions a human actually asks of a multi-view projection bake:

* did anything fail to get painted at all?            -> ``coverage``, ``bare_area``
* do view boundaries show as visible seams?          -> ``seam_disagreement``
* is the material one material, or a patchwork?      -> ``chroma_entropy``
* is the result crisp?                                -> ``edge_energy`` (reported only)

Definitions
-----------
``coverage``
    ``UvBaker.coverage()``: fraction of UV-covered atlas texels that received
    any weight from any view.  Reported, not recomputed.

``bare_area``
    Four preview orbit renders are produced with
    :func:`spz_tex.preview.render_orbit` on a ``(28, 28, 28)`` background.  For
    each render the geometry silhouette is obtained from the same camera with
    :func:`spz_tex.renderer.render_view` (``.covered``), so the skybox is
    excluded by construction rather than by colour.  A pixel is *bare* when its
    preview colour equals the colour the very same camera and shader produce
    for an atlas that is entirely background.  That reference is required
    because the preview is lit: the hemisphere shading turns an untextured
    ``(28, 28, 28)`` texel into anything from roughly 12 to 30 depending on the
    normal, so an unshaded ``== (28, 28, 28)`` test would report ~0 on every
    run.  The metric averages the four views.  It catches holes that
    ``coverage`` cannot see: an atlas texel can be *written* yet still resolve
    to background after dilation / masking, and UV islands can be covered with
    a colour that reads as a hole.

``seam_disagreement``
    Chromaticity is brightness-free colour: ``c = rgb / (r + g + b)`` per
    texel, so a seam that is only a lighting difference scores zero while a
    hue/saturation jump scores high.  On every pair of horizontally or
    vertically adjacent atlas texels where **both** are written
    (``dominant_view_map >= 0``) the Euclidean distance ``|c_i - c_j|`` is
    taken.  Pairs are split by whether the two texels are dominated by the
    *same* view or by *different* views.  The metric is

        mean(chromaticity distance over view-boundary pairs)
        ----------------------------------------------------
        mean(chromaticity distance over same-view neighbour pairs)

    A value near ``1.0`` means a view boundary is no more visible than the
    interior of a view: no seam.  Values above ``1.0`` mean boundaries carry
    extra colour disagreement, i.e. visible seams.  The ratio is undefined
    when there is no interior disagreement at all (a solid-colour atlas); it
    is reported as ``0.0`` when the boundaries are equally clean and as
    ``inf`` when boundaries disagree while interiors do not.

``chroma_entropy``
    Hue/saturation spread of the *written* covered texels, independent of
    brightness.  RGB is converted to HSV; a joint 2-D histogram over hue
    (18 bins) and saturation (4 bins) is turned into a Shannon entropy and
    normalised by ``log2(18 * 4)``, giving ``0..1``.  ``0`` is one flat
    colour, ``1`` is a spread over every hue/saturation bin.  Lower is a more
    uniform material.  Texels are counted, not surface area, so the number is
    comparable only between runs of the same mesh (UV density is fixed).

``edge_energy``
    Mean gradient magnitude of the grayscale preview renders, inside the
    silhouette, averaged over the four views, in 0..255 luma units per pixel.
    It is a crispness proxy and is **reported but never used for ranking**:
    sharp noise and sharp detail look the same to it, and a preview is a lit
    render, so this one is not shading-invariant.

All metrics are computed on the final atlas, after the refine loop, which is
what the CLI saves; the baker is only read (``coverage``, ``weight_map``,
``dominant_view_map``, ``uv_covered_mask``).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from spz_tex import preview as preview_mod
from spz_tex.coverage import frame_view
from spz_tex.renderer import render_view

__all__ = ["score", "seam_disagreement"]

#: Background the preview renders are composed against.
_PREVIEW_BACKGROUND = (28, 28, 28)

#: Hue and saturation bins of the chroma histogram.
_HUE_BINS = 18
_SAT_BINS = 4


def _preview_cameras(mesh, *, res: int, count: int):
    """Rebuild the cameras :func:`spz_tex.preview.render_orbit` uses.

    ``render_orbit`` returns images only, and ``bare_area`` needs the
    silhouette from the *same* camera, so the framing is repeated here with
    the exact defaults of ``render_orbit`` (40 degree vertical fov, 1.15
    margin, 12 degree elevation, azimuths evenly spaced from 0).
    """
    elevation = math.radians(12.0)
    cos_elevation = math.cos(elevation)
    views = []
    for index in range(count):
        azimuth = math.radians(360.0 * index / count)
        direction = np.array(
            [
                math.sin(azimuth) * cos_elevation,
                math.sin(elevation),
                math.cos(azimuth) * cos_elevation,
            ],
            dtype=np.float64,
        )
        views.append(
            frame_view(
                mesh,
                direction,
                fov_y_deg=40.0,
                margin=1.15,
                width=res,
                height=res,
            )
        )
    return views


def _silhouettes(mesh, views) -> list[np.ndarray]:
    """Covered-pixel mask of each camera, from the geometry-only render."""
    return [np.asarray(render_view(mesh, view).covered, dtype=bool) for view in views]


def _bare_area(
    images: list[Image.Image],
    silhouettes: list[np.ndarray],
    references: list[Image.Image],
) -> float:
    """Mean fraction of silhouette pixels that render as bare background.

    ``references`` are the same cameras rendering an all-background atlas, so
    the comparison includes the preview's lighting.  See the module docstring.
    """
    fractions = []
    for image, silhouette, reference in zip(
        images, silhouettes, references, strict=True
    ):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        bare_rgb = np.asarray(reference.convert("RGB"), dtype=np.uint8)
        if rgb.shape[:2] != silhouette.shape:
            raise ValueError(
                f"preview {rgb.shape[:2]} and silhouette {silhouette.shape} differ"
            )
        if not np.any(silhouette):
            continue
        is_background = np.all(rgb == bare_rgb, axis=2)
        fractions.append(
            float(np.count_nonzero(is_background & silhouette))
            / float(np.count_nonzero(silhouette))
        )
    return float(np.mean(fractions)) if fractions else 0.0


def _edge_energy(images: list[Image.Image], silhouettes: list[np.ndarray]) -> float:
    """Mean per-pixel gradient magnitude of the preview, inside the silhouette."""
    energies = []
    for image, silhouette in zip(images, silhouettes, strict=True):
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
        luma = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
        gy, gx = np.gradient(luma)
        magnitude = np.hypot(gx, gy)
        # Erode by one pixel so the silhouette border, which always has a hard
        # background-to-model step, does not dominate the number.
        inner = silhouette.copy()
        inner[1:] &= silhouette[:-1]
        inner[:-1] &= silhouette[1:]
        inner[:, 1:] &= silhouette[:, :-1]
        inner[:, :-1] &= silhouette[:, 1:]
        if not np.any(inner):
            continue
        energies.append(float(magnitude[inner].mean()))
    return float(np.mean(energies)) if energies else 0.0


def _chromaticity(rgb: np.ndarray) -> np.ndarray:
    """RGB in 0..255 -> chromaticity (r, g, b) / (r + g + b)."""
    values = rgb.astype(np.float64)
    total = values.sum(axis=2, keepdims=True)
    return values / np.maximum(total, 1e-9)


def seam_disagreement(
    atlas: Image.Image, dominant: np.ndarray, written: np.ndarray
) -> dict:
    """Ratio of chromaticity jumps at view boundaries to same-view interiors.

    Public because :mod:`spz_tex.grow` measures ``GrowStep.seam_before`` with
    it (without paying for the rubric's preview orbit renders).  The returned
    dict has ``ratio`` plus the raw boundary/interior means and pair counts.
    """
    rgb = np.asarray(atlas.convert("RGB"), dtype=np.uint8)
    chroma = _chromaticity(rgb)
    valid = written & (dominant >= 0)

    boundary_sum = 0.0
    boundary_count = 0
    interior_sum = 0.0
    interior_count = 0

    for axis in (0, 1):
        left = [slice(None), slice(None)]
        right = [slice(None), slice(None)]
        if axis == 0:
            left[0] = slice(None, -1)
            right[0] = slice(1, None)
        else:
            left[1] = slice(None, -1)
            right[1] = slice(1, None)
        left = tuple(left)
        right = tuple(right)

        pair_ok = valid[left] & valid[right]
        if not np.any(pair_ok):
            continue
        distance = np.linalg.norm(chroma[left] - chroma[right], axis=2)
        different = pair_ok & (dominant[left] != dominant[right])
        same = pair_ok & (dominant[left] == dominant[right])

        boundary_sum += float(distance[different].sum())
        boundary_count += int(np.count_nonzero(different))
        interior_sum += float(distance[same].sum())
        interior_count += int(np.count_nonzero(same))

    boundary_mean = boundary_sum / boundary_count if boundary_count else 0.0
    interior_mean = interior_sum / interior_count if interior_count else 0.0

    if interior_mean > 1e-12:
        ratio = boundary_mean / interior_mean
    elif boundary_mean <= 1e-12:
        ratio = 0.0
    else:
        ratio = float("inf")

    return {
        "ratio": float(ratio),
        "boundary_mean": float(boundary_mean),
        "interior_mean": float(interior_mean),
        "boundary_pairs": int(boundary_count),
        "interior_pairs": int(interior_count),
    }


def _chroma_entropy(atlas: Image.Image, texels: np.ndarray) -> float:
    """Normalised Shannon entropy of a hue x saturation histogram."""
    rgb = np.asarray(atlas.convert("RGB"), dtype=np.float64) / 255.0
    selected = rgb[texels]
    if selected.size == 0:
        return 0.0

    r, g, b = selected[:, 0], selected[:, 1], selected[:, 2]
    high = selected.max(axis=1)
    low = selected.min(axis=1)
    delta = high - low
    saturation = np.divide(delta, high, out=np.zeros_like(delta), where=high > 1e-9)

    hue = np.zeros_like(high)
    nonzero = delta > 1e-9
    red_dominant = nonzero & (high == r)
    green_dominant = nonzero & (high == g) & ~red_dominant
    blue_dominant = nonzero & ~red_dominant & ~green_dominant
    hue[red_dominant] = (
        (g[red_dominant] - b[red_dominant]) / delta[red_dominant]
    ) % 6.0
    hue[green_dominant] = (b[green_dominant] - r[green_dominant]) / delta[
        green_dominant
    ] + 2.0
    hue[blue_dominant] = (r[blue_dominant] - g[blue_dominant]) / delta[
        blue_dominant
    ] + 4.0
    hue = (hue / 6.0) % 1.0

    hue_bin = np.clip((hue * _HUE_BINS).astype(np.int64), 0, _HUE_BINS - 1)
    sat_bin = np.clip((saturation * _SAT_BINS).astype(np.int64), 0, _SAT_BINS - 1)
    flat = hue_bin * _SAT_BINS + sat_bin
    counts = np.bincount(flat, minlength=_HUE_BINS * _SAT_BINS).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    return max(0.0, entropy / math.log2(_HUE_BINS * _SAT_BINS))


def score(
    mesh,
    layout,
    atlas: Image.Image,
    baker,
    *,
    res: int = 512,
    preview_view_count: int = 4,
) -> dict:
    """Measure one finished bake with shading-invariant quality metrics.

    Parameters
    ----------
    mesh:
        Normalised mesh the bake was produced from (the baker's ``mesh``).
    layout:
        UV layout used by the bake (the baker's ``layout``).
    atlas:
        Final atlas image, e.g. ``baker.result(background=(28, 28, 28))`` or
        the CLI's saved ``atlas.png``.
    baker:
        The :class:`spz_tex.project.UvBaker` that produced ``atlas``.  Read
        only: ``coverage()``, ``weight_map()``, ``dominant_view_map()`` and
        ``uv_covered_mask()`` are used.
    res:
        Edge length of each square preview render.
    preview_view_count:
        Number of evenly spaced preview cameras.

    Returns
    -------
    dict
        Floats under the keys ``coverage``, ``bare_area``,
        ``seam_disagreement``, ``chroma_entropy`` and ``edge_energy``, the
        supporting counts under ``seam_*``, and a ``metric_notes`` mapping of
        one-line explanations suitable for a report.
    """
    count = max(1, int(preview_view_count))
    cameras = _preview_cameras(mesh, res=int(res), count=count)
    images = preview_mod.render_orbit(
        mesh,
        atlas,
        layout,
        n=count,
        res=int(res),
    )
    bare_atlas = Image.new("RGB", atlas.size, _PREVIEW_BACKGROUND)
    references = preview_mod.render_orbit(
        mesh,
        bare_atlas,
        layout,
        n=count,
        res=int(res),
    )
    silhouettes = _silhouettes(mesh, cameras)

    dominant = np.asarray(baker.dominant_view_map(), dtype=np.int64)
    written = np.asarray(baker.weight_map(), dtype=np.float32) > 0.0
    covered = np.asarray(baker.uv_covered_mask(), dtype=bool)
    if dominant.shape != written.shape or written.shape != covered.shape:
        raise ValueError(
            "atlas, dominant view map, weight map and coverage mask disagree "
            f"on shape: {atlas.size}, {dominant.shape}, {written.shape}, "
            f"{covered.shape}"
        )

    seams = seam_disagreement(atlas, dominant, written)
    entropy = _chroma_entropy(atlas, covered & written)

    metrics = {
        "coverage": float(baker.coverage()),
        "bare_area": _bare_area(images, silhouettes, references),
        "seam_disagreement": seams["ratio"],
        "chroma_entropy": float(entropy),
        "edge_energy": _edge_energy(images, silhouettes),
        "seam_boundary_chroma": seams["boundary_mean"],
        "seam_interior_chroma": seams["interior_mean"],
        "seam_boundary_pairs": seams["boundary_pairs"],
        "seam_interior_pairs": seams["interior_pairs"],
        "metric_notes": {
            "coverage": "fraction of UV-covered atlas texels any view painted",
            "bare_area": (
                "mean fraction of silhouette pixels left at the 28,28,28 "
                "preview background over 4 orbit renders (holes)"
            ),
            "seam_disagreement": (
                "chromaticity jump at view boundaries / same-view neighbour "
                "jump; 1.0 = no seam, >1 = visible seam"
            ),
            "chroma_entropy": (
                "normalised hue x saturation entropy of written texels, 0..1; "
                "lower = more uniform material"
            ),
            "edge_energy": (
                "mean luma gradient magnitude of the preview (crispness "
                "proxy, reported only, shading-dependent)"
            ),
            "seam_boundary_chroma": "mean chromaticity distance across view boundaries",
            "seam_interior_chroma": "mean chromaticity distance inside one view",
            "seam_boundary_pairs": "number of adjacent written texel pairs across views",
            "seam_interior_pairs": "number of adjacent written texel pairs in one view",
        },
    }
    return metrics
