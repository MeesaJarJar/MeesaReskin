"""Retopology with texture reprojection ("decimate, re-unwrap, transfer").

A 250k-face photogrammetry / Poisson reconstruction is not a game asset.  This
module turns it into a low-poly mesh that keeps the texture we already baked:
the surface is quadric-decimated, re-unwrapped, and every texel of the *new*
atlas receives the colour found at the nearest point of the *original* surface
in the *old* atlas.  No diffusion, no network, no new art - only a resampling
of the existing bake.

Pipeline
--------
1. **Decimate** with Open3D's :func:`simplify_quadric_decimation` on a
   position-welded copy (the ``MeshData`` is un-welded at UV seams, which would
   otherwise pin the collapser to the old chart borders).  Quadric collapse
   never cuts holes into a closed input and preserves the boundary loops of an
   open one, so a watertight mesh stays watertight.  Open3D can stall on
   non-manifold soup - a Poisson reconstruction may refuse to go below a few
   thousand faces - in which case the trimesh / ``fast_simplification`` quadric
   is tried as well and the closer result wins (a closed input keeps the closed
   result).  :func:`_decimate` logs which path ran.
2. **Re-unwrap** with :func:`spz_tex.ingest.unwrap_mesh(strategy="auto")`, so the
   atlas is chart-bounded exactly like the rest of the package (xatlas, box
   projection fallback above ``max(50, faces // 200)`` charts).
3. **Transfer** by sampling the original surface deterministically (area
   weighted, ``seed``), building a :class:`scipy.spatial.cKDTree` over those
   sample positions, and, for every texel of the new atlas, copying the source
   atlas colour at the nearest sample's UV.  The texel's world position comes
   from :meth:`spz_tex.project.UvBaker.texel_positions`, i.e. the same
   UV -> world rasterisation the baker uses, and the source atlas is read with
   :meth:`spz_tex.geometry.AtlasUvLayout.map_uv_image` - the same convention
   the baker writes with.  KD queries are chunked so a 2048 atlas never asks
   for millions of neighbours in one call.
4. **Fill** pinholes with :func:`spz_tex.project.dilate_rgb` (5 texels), the
   same seam dilation :meth:`UvBaker.result` applies; texels outside the new
   UV layout stay background ``(24, 24, 24)``.

Determinism
-----------
Open3D's quadric decimation and xatlas are deterministic for a fixed input;
the surface sampling uses ``np.random.default_rng(seed)`` with a cumulative
area table (no ``choice``), and every KD query is independent.  Two calls
therefore produce byte-identical atlases.

Memory
------
The atlas is ``atlas_size ** 2`` texels.  Sampling the original surface costs
``samples * (3 + 3 + 2)`` float64 (about 26 MB at the default 400k), the UvBaker
buffers are the usual ``UvBaker`` allocation, and each chunk of KD queries is
bounded by ``_KD_CHUNK`` positions (about 3 MB).  Nothing scales with
``atlas_size ** 2 * samples``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .geometry import build_uv_layout, mesh_data_from_trimesh
from .ingest import count_uv_charts, unwrap_mesh
from .project import UvBaker, dilate_rgb
from .types import MeshData, UvLayout

logger = logging.getLogger(__name__)

#: Atlas background for texels the new UV layout does not cover, matching
#: :meth:`spz_tex.project.UvBaker.result`.
BACKGROUND: tuple[int, int, int] = (24, 24, 24)

#: Dilation radius in texels, matching ``UvBaker.result``'s ``dilate_px``.
DILATE_PX = 5

#: KD queries per chunk.  Bounds the temporary ``(chunk, 3)`` float64 query
#: buffer and the matching result arrays; never the whole atlas at once.
_KD_CHUNK = 1 << 17

#: Positives below this are treated as zero-area triangles when sampling.
_AREA_EPS = 1e-18


@dataclass
class RetopoReport:
    """What :func:`retopo` did, for CLI/log output and tests."""

    faces_before: int = 0
    faces_after: int = 0
    charts: int = 0
    samples: int = 0
    seconds: float = 0.0
    strategy: str = ""
    max_charts: int | None = None
    decimation: str = ""


def retopo(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    *,
    target_faces: int = 20_000,
    samples: int = 400_000,
    atlas_size: int = 2048,
    seed: int = 0,
    unwrap_strategy: str = "auto",
    max_charts: int | None = None,
) -> tuple[MeshData, Image.Image, UvLayout, RetopoReport]:
    """Decimate ``mesh``, re-unwrap it and transfer ``atlas`` onto the new UVs.

    Parameters
    ----------
    mesh:
        Textured source mesh, in world space (what the rest of the package
        hands around).  Not modified.
    atlas:
        The source texture atlas, matching ``layout``.  Converted to RGB.
    layout:
        Mapping from ``mesh.uvs`` into ``atlas``.  Only its UV mapping is used:
        the colour is resampled geometrically, not UV-indexed, so re-unwrapping
        is free to move islands.
    target_faces:
        Desired triangle count of the result.  Must be ``>= 100`` and strictly
        smaller than ``mesh.face_count``.  The simplifier aims for exactly this
        number but the result may be a few triangles below it.
    samples:
        Points sampled on the *original* surface for the nearest-surface
        lookup.  More points = more faithful transfer and a larger KD tree;
        400k is a good default for models normalised to a unit sphere.
    atlas_size:
        Edge length of the new atlas in texels.  This is also the unwrap
        resolution hint.
    seed:
        Seed for the area-weighted surface sampling.  The rest of the pipeline
        is deterministic, so this fixes the whole result.
    unwrap_strategy:
        Passed to :func:`spz_tex.ingest.unwrap_mesh`.  ``"auto"`` (the default)
        prefers xatlas and falls back to box projection.
    max_charts:
        Chart budget for the ``"auto"`` unwrap.  ``None`` uses the ingest
        default (``max(50, faces // 200)``).  The CLI passes
        ``max(200, target_faces // 20)`` for Poisson reconstructions, whose box
        projection overlaps UV islands and duplicates texel writes.

    Returns
    -------
    ``(mesh_low, atlas_new, layout_new, report)``.  The mesh is normalised
    exactly as the input was (``mesh_data_from_trimesh(normalize=False)``), so
    both describe the same world space and can be rendered with the same
    camera.

    Raises
    ------
    ValueError
        ``target_faces`` is below 100 or not below the current face count,
        ``samples`` is not positive, the atlas is not a PIL image, or the
        atlas size is unusable.
    """
    started = time.perf_counter()
    faces_before = int(mesh.face_count)
    target = int(target_faces)
    sample_count = int(samples)
    size = int(atlas_size)

    if target < 100:
        raise ValueError(f"target_faces must be >= 100, got {target}")
    if target >= faces_before:
        raise ValueError(
            f"target_faces must be below the mesh's {faces_before} faces, "
            f"got {target}"
        )
    if sample_count < 1:
        raise ValueError(f"samples must be >= 1, got {sample_count}")
    if size < 4:
        raise ValueError(f"atlas_size must be >= 4, got {size}")
    if not isinstance(atlas, Image.Image):
        raise TypeError(f"atlas must be a PIL image, got {type(atlas)!r}")
    if np.asarray(mesh.faces).size == 0:
        raise ValueError("mesh has no faces")

    logger.info(
        "retopo: %d -> %d faces, %d samples, %d atlas",
        faces_before,
        target,
        sample_count,
        size,
    )

    # -- 1. decimate ------------------------------------------------------
    low_trimesh, method = _decimate(mesh, target)
    logger.info("retopo: decimated with %s", method)

    # -- 2. re-unwrap -----------------------------------------------------
    unwrapped, strategy = unwrap_mesh(
        low_trimesh,
        resolution=size,
        strategy=str(unwrap_strategy),
        max_charts=max_charts,
    )
    # ``normalize=False`` is essential: the source samples are in the input's
    # (already normalised) world space, and re-normalising the decimated copy
    # would shift it by the vertices the collapse removed.
    new_mesh = mesh_data_from_trimesh(
        unwrapped, source_path=mesh.source_path, name=mesh.name, normalize=False
    )
    # ``load_mesh`` attaches the normalization matrix as a dynamic attribute;
    # ``mesh_data_from_trimesh(normalize=False)`` does not create one.  Copy it
    # so ``denormalize_vertices`` writes the low-poly asset back at the input's
    # real-world scale instead of a unit sphere.
    normalization = getattr(mesh, "normalization", None)
    if normalization is not None:
        new_mesh.normalization = normalization
    new_layout = build_uv_layout(new_mesh)
    charts = count_uv_charts(new_mesh)
    logger.info(
        "retopo: unwrapped with %s, %d charts, %d vertices",
        strategy,
        charts,
        new_mesh.vertex_count,
    )

    # -- 3. nearest-surface texture transfer ------------------------------
    atlas_new = _transfer(
        mesh,
        atlas,
        layout,
        new_mesh,
        new_layout,
        samples=sample_count,
        size=size,
        seed=int(seed),
    )

    report = RetopoReport(
        faces_before=faces_before,
        faces_after=int(new_mesh.face_count),
        charts=int(charts),
        samples=sample_count,
        seconds=time.perf_counter() - started,
        strategy=strategy,
        max_charts=max_charts,
        decimation=method,
    )
    logger.info(
        "retopo: %d -> %d faces, %d charts, %.2fs",
        report.faces_before,
        report.faces_after,
        report.charts,
        report.seconds,
    )
    return new_mesh, atlas_new, new_layout, report


# ---------------------------------------------------------------------------
# Decimation
# ---------------------------------------------------------------------------


def _decimate(mesh: MeshData, target_faces: int) -> tuple[object, str]:
    """Quadric-decimate ``mesh`` to about ``target_faces`` triangles.

    Returns ``(trimesh.Trimesh, method)`` where ``method`` names the
    simplifier that actually ran.  Open3D is imported here, not at module
    import time, so a run that never retopologises does not pay for it.

    Open3D is the primary simplifier, but its collapse only accepts
    manifold-valid moves: on non-manifold soup (a Poisson reconstruction, for
    example) it can stall thousands of faces above the target and return a
    perfectly valid but far too dense mesh.  When the result misses the target
    by more than ~10% the trimesh / ``fast_simplification`` quadric is tried
    too, and whichever lands closer wins - except that a closed input keeps
    the closed result.  The chosen method is logged by :func:`retopo`.
    """
    import trimesh

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)

    # Position-only weld: the input is un-welded at UV seams, and leaving the
    # seam vertices split would stop the collapse from ever crossing a seam.
    welded, inverse = np.unique(np.round(verts, 6), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    welded_faces = inverse[faces.reshape(-1)].reshape(-1, 3)
    keep = (
        (welded_faces[:, 0] != welded_faces[:, 1])
        & (welded_faces[:, 1] != welded_faces[:, 2])
        & (welded_faces[:, 0] != welded_faces[:, 2])
    )
    welded_faces = welded_faces[keep]
    if welded_faces.size == 0:
        raise ValueError("mesh has no non-degenerate triangles to decimate")

    welded_mesh = trimesh.Trimesh(
        vertices=welded, faces=welded_faces, process=True
    )

    open3d_result = None
    try:
        import open3d as o3d
    except ImportError:  # pragma: no cover - open3d is a declared dependency
        return _decimate_trimesh(welded_mesh, target_faces)

    try:
        tri = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(welded),
            o3d.utility.Vector3iVector(welded_faces.astype(np.int32)),
        )
        tri.remove_duplicated_vertices()
        tri.remove_degenerate_triangles()
        simplified = tri.simplify_quadric_decimation(
            target_number_of_triangles=int(target_faces)
        )
        simplified.remove_degenerate_triangles()
        simplified.remove_duplicated_vertices()
        out_verts = np.asarray(simplified.vertices, dtype=np.float64)
        out_faces = np.asarray(simplified.triangles, dtype=np.int64)
        if out_faces.shape[0] == 0:
            raise RuntimeError("open3d returned an empty mesh")
        # ``process=True`` removes vertices the collapses orphaned and welds
        # the identical ones; no UVs exist yet, so nothing can be lost.
        open3d_result = trimesh.Trimesh(
            vertices=out_verts, faces=out_faces, process=True
        )
    except Exception as exc:  # noqa: BLE001 - fall back to trimesh
        logger.warning(
            "retopo: open3d decimation failed (%s); trying trimesh", exc
        )

    if open3d_result is not None and _close_enough(
        len(open3d_result.faces), target_faces
    ):
        return open3d_result, "open3d"

    try:
        fallback = _decimate_trimesh(welded_mesh, target_faces)
    except RuntimeError:
        if open3d_result is None:
            raise
        logger.warning(
            "retopo: trimesh fallback failed; keeping open3d's %d faces "
            "for a %d-face target",
            len(open3d_result.faces),
            target_faces,
        )
        return open3d_result, "open3d"

    if open3d_result is None:
        return fallback
    return _pick_decimation(
        open3d_result, fallback[0], target_faces, welded_mesh
    )


def _close_enough(face_count: int, target_faces: int) -> bool:
    """Whether a decimation landed within 10% (or 10 faces) of the target."""
    tolerance = max(10, round(0.10 * target_faces))
    return abs(int(face_count) - int(target_faces)) <= tolerance


def _pick_decimation(open3d_result, fallback, target_faces: int, welded_mesh):
    """Choose between the two quadric results (see :func:`_decimate`)."""
    import trimesh

    open3d_faces = len(open3d_result.faces)
    trimesh_faces = len(fallback.faces)
    if abs(trimesh_faces - target_faces) >= abs(open3d_faces - target_faces):
        logger.info(
            "retopo: open3d %d faces is at least as close to %d as trimesh's "
            "%d; keeping open3d",
            open3d_faces,
            target_faces,
            trimesh_faces,
        )
        return open3d_result, "open3d"

    # A closed input must stay closed: only prefer the trimesh result when it
    # did not punch holes into the surface.
    if welded_mesh.is_watertight:
        fallback_surface = trimesh.Trimesh(
            fallback.vertices, fallback.faces, process=True
        )
        if not fallback_surface.is_watertight:
            logger.info(
                "retopo: trimesh reached %d faces but opened the closed "
                "surface; keeping open3d's %d",
                trimesh_faces,
                open3d_faces,
            )
            return open3d_result, "open3d"

    logger.info(
        "retopo: open3d stalled at %d faces for a %d target; trimesh reached "
        "%d, using it",
        open3d_faces,
        target_faces,
        trimesh_faces,
    )
    return fallback, "trimesh"


def _decimate_trimesh(
    welded_mesh: object, target_faces: int
) -> tuple[object, str]:
    """Fallback quadric decimation through trimesh / ``fast_simplification``."""
    try:
        result = welded_mesh.simplify_quadric_decimation(  # type: ignore[attr-defined]
            face_count=int(target_faces)
        )
    except Exception as exc:
        raise RuntimeError(
            "quadric decimation failed: open3d was unavailable or rejected the "
            f"mesh and the trimesh fallback also failed ({exc})"
        ) from exc
    if result is None or len(result.faces) == 0:  # pragma: no cover - defensive
        raise RuntimeError("quadric decimation returned an empty mesh")
    return result, "trimesh"


# ---------------------------------------------------------------------------
# Texture transfer
# ---------------------------------------------------------------------------


def _transfer(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    new_mesh: MeshData,
    new_layout: UvLayout,
    *,
    samples: int,
    size: int,
    seed: int,
) -> Image.Image:
    """Resample ``atlas`` onto ``new_mesh``'s texels by nearest surface point."""
    source = np.asarray(atlas.convert("RGB"), dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    positions, sample_uv = _sample_surface(mesh, samples, rng)
    if positions.shape[0] == 0:  # pragma: no cover - guarded by face count
        raise ValueError("mesh has no surface area to sample")

    # The atlas is read through the layout's image convention, exactly like
    # ``UvBaker`` writes it.
    mapper = getattr(layout, "map_uv_image", None) or layout.map_uv
    atlas_uv, _tile = mapper(sample_uv)
    atlas_uv = np.asarray(atlas_uv, dtype=np.float64).reshape(-1, 2)
    colours = _sample_bilinear(source, atlas_uv)

    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(positions, dtype=np.float64))

    # Texel world positions from the same rasterisation the baker uses.
    baker = UvBaker(new_mesh, new_layout, size=size)
    flat_index, texel_positions = baker.texel_positions()

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    weight = np.zeros((size, size), dtype=np.float32)
    if flat_index.size:
        written = np.empty((flat_index.size, 3), dtype=np.float32)
        # Chunked KD lookup: the full atlas is millions of texels, and
        # ``tree.query`` materialises its result arrays.
        for start in range(0, flat_index.size, _KD_CHUNK):
            stop = min(start + _KD_CHUNK, flat_index.size)
            query = np.asarray(texel_positions[start:stop], dtype=np.float64)
            _, nearest = tree.query(query, k=1, workers=-1)
            written[start:stop] = colours[nearest]

        canvas.reshape(-1, 3)[flat_index] = written
        weight.reshape(-1)[flat_index] = 1.0

        # Same seam dilation as UvBaker.result: bleed written texels outwards
        # so blending across island borders never reaches the background.
        canvas, weight = dilate_rgb(canvas, weight, DILATE_PX)

    bg = np.asarray(BACKGROUND, dtype=np.float32)
    filled = weight > 0
    image = np.where(filled[..., None], canvas, bg)
    logger.info(
        "retopo: transfer wrote %d texels (%.1f%% of %dx%d)",
        int(np.count_nonzero(filled)),
        100.0 * np.count_nonzero(filled) / float(size * size),
        size,
        size,
    )
    return Image.fromarray(
        np.clip(np.rint(image), 0.0, 255.0).astype(np.uint8), "RGB"
    )


def _sample_surface(
    mesh: MeshData, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted, seeded point sample of ``mesh``'s surface.

    Returns ``(positions, uvs)``: ``(N, 3)`` world positions and ``(N, 2)``
    model UVs at the same points.  Uses a cumulative-area table rather than
    ``Generator.choice`` so the cost is ``O(F log F + N log F)`` and the result
    depends only on ``seed`` and the input.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    uvs = np.asarray(mesh.uvs, dtype=np.float64).reshape(-1, 2)

    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(areas.sum())
    if not np.isfinite(total) or total <= _AREA_EPS:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    cumulative = np.cumsum(areas)
    # ``side="right"`` on ``u * total`` skips zero-area faces ahead of the hit
    # without ever indexing past the last face; the clip only guards the
    # floating-point equality against ``total`` itself.
    picks = np.searchsorted(cumulative, rng.random(int(count)) * total, side="right")
    picks = np.clip(picks, 0, areas.shape[0] - 1)

    # Uniform barycentric sample of a triangle.
    r1 = np.sqrt(rng.random(int(count)))
    r2 = rng.random(int(count))
    bary = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)

    chosen = tri[picks]
    positions = np.einsum("ni,nij->nj", bary, chosen)
    sample_uv = np.einsum("ni,nij->nj", bary, uvs[faces[picks]])
    return positions, sample_uv


def _sample_bilinear(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinearly sample an ``(H, W, 3)`` image at top-left-origin ``uv``.

    Identical convention to :func:`spz_tex.preview._sample_bilinear`: a UV at a
    texel centre maps to that texel and coordinates clamp to the edge (no
    wrap-around seam).
    """
    height, width = texture.shape[0], texture.shape[1]
    u = np.clip(uv[:, 0], 0.0, 1.0)
    v = np.clip(uv[:, 1], 0.0, 1.0)
    x = np.clip(u * float(width) - 0.5, 0.0, width - 1.0)
    y = np.clip(v * float(height) - 0.5, 0.0, height - 1.0)

    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[:, None].astype(np.float32)
    fy = (y - y0)[:, None].astype(np.float32)

    top = texture[y0, x0] * (1.0 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1.0 - fx) + texture[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


__all__ = ["BACKGROUND", "DILATE_PX", "RetopoReport", "retopo"]
