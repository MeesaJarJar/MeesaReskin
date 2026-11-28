"""CPU ambient-occlusion bake into the UV atlas.

The AO map is authored in atlas image space, exactly like the albedo bake: texel
``(col, row)`` of the returned array is the texel the exported UVs sample, with
row 0 at the top.  ``bake_ao`` recovers each texel's world-space surface point
from its triangle (the same barycentric texel rasterisation
:meth:`spz_tex.project.UvBaker.texel_positions` uses), shoots a cosine-weighted
hemisphere of rays around the interpolated smooth normal and keeps the fraction
of the hemisphere that escapes the mesh within ``distance``.

Why a private ray caster
------------------------
``trimesh``'s ray API needs an acceleration structure (``rtree`` or
``pyembree``) for anything but toy scenes; neither is a dependency of this
project.  With only the pure-Python fallback, ``intersects_first`` walks every
triangle per ray, which is orders of magnitude too slow for millions of rays.
:func:`_cast_nearest` therefore builds a small median-split BVH (``leaf_size``
faces per leaf) in numpy and traverses it with vectorised ray packets: every
node is visited once with the *set* of rays that reached it, so the Python work
scales with the number of nodes, not the number of rays.  Results are identical
to ``trimesh``'s Mobius-style ray/triangle test (Moller-Trumbore, any orientation)
but without an optional binary dependency.

Budget and the internal resolution cap
--------------------------------------
A 512x512 bake of the 2,156-face leather bag with 16 samples is roughly 3.2
million rays; the vectorised BVH finishes that in ~13 s on the development
machine, inside the ~20 s budget.  :data:`MAX_RAYS` still caps one bake at 4
million rays so a denser model, a 1024 atlas or a slower CPU cannot run for
minutes unnoticed.  When ``covered_texels * samples`` exceeds the cap the AO is
computed on a coarser internal grid and upsampled to the requested resolution
with :func:`upsample_ao`, which is island-aware and therefore does not smear AO
across UV seams.  The internal grid is derived from the requested ``res`` and
the actual UV coverage, so a sparse atlas keeps full resolution while a dense
one is computed at a smaller square and upsampled.  The cap is a module
constant so callers can raise it at the cost of wall time; nothing is degraded
silently -- the chosen grid is logged at INFO level.

Micro-detail below the internal grid (a crease narrower than two internal
texels) is blurred by the upsample; everything AO normally conveys (contact
shading, creases, interior corners) is low frequency enough that the result
reads the same.  Set :data:`MAX_RAYS` very high to force a full-resolution bake.

Occlusion response
------------------
A hit does not contribute all-or-nothing: the visibility of one ray falls off
linearly from :data:`_CONTACT_VISIBILITY` at ``t = 0`` to ``1.0`` at
``t = distance``.  A wall just under the surface therefore darkens a point
strongly, while a wall at the end of the search radius barely does, which is the
"binary-ish with a small falloff" behaviour contact shading needs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from .project import UvBaker

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from PIL import Image

    from .types import MeshData, UvLayout

__all__ = ["MAX_RAYS", "apply_ao", "bake_ao", "upsample_ao"]

_LOG = logging.getLogger(__name__)

#: Maximum number of rays one :func:`bake_ao` call may cast at full requested
#: resolution.  Above this the bake runs on a coarser internal grid and the
#: result is edge-aware upsampled.  The measured 512x512/16 bake of the 2,156
#: face bag is ~3.3M rays, so the default leaves full-resolution bag bakes
#: alone; see the module docstring.
MAX_RAYS = 4_000_000

#: Visibility of a ray that hits geometry immediately at the texel: 90 % dark.
_CONTACT_VISIBILITY = 0.10

#: Fraction of the bounding-sphere radius used when ``distance`` is omitted.
_DEFAULT_DISTANCE_FRACTION = 0.35

#: Largest triangle count per BVH leaf.  Bigger leaves trade box tests for
#: triangle tests; 24 measured best on the 2k-face reference mesh.
_LEAF_SIZE = 24

#: Rays per vectorised intersection block inside a leaf (memory knob only).
_RAY_BLOCK = 4096

#: Origin offset along the normal, as a fraction of the bounding-sphere radius,
#: to keep a ray from immediately re-hitting the triangle it started on.
_SELF_OFFSET = 1e-3

#: Minimum ray parameter, same reasoning as :data:`_SELF_OFFSET`.
_MIN_T = 5e-4

#: Golden-ratio increment used to stratify the cosine hemisphere.
_GOLDEN = 0.6180339887498949


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def bake_ao(
    mesh: MeshData,
    layout: UvLayout,
    *,
    res: int = 512,
    samples: int = 16,
    distance: float | None = None,
    strength: float = 0.7,
    seed: int = 0,
) -> np.ndarray:
    """Bake an ambient-occlusion map into the mesh's UV atlas.

    Parameters
    ----------
    mesh:
        Normalised mesh with per-vertex UVs (see
        :func:`spz_tex.geometry.load_mesh`).  Only positions, normals and the
        faces are read; the source texture is irrelevant.
    layout:
        Atlas layout the texels are addressed through.  The same mapping the
        albedo baker uses (:meth:`UvLayout.map_uv_image`) is used here, so the
        returned AO map lines up texel-for-texel with a baked albedo atlas.
    res:
        Requested atlas edge length.  The result is always ``(res, res)``.
    samples:
        Rays per texel.  Zero returns an all-unoccluded map.
    distance:
        Maximum occluder distance in world units.  ``None`` uses 35 % of the
        mesh's bounding-sphere radius (about 0.35 for a normalised model).
    strength:
        Contrast applied to the returned map: ``1 - strength * (1 - raw)``.
        The returned values are therefore already darkened.  If you then call
        :func:`apply_ao`, pass ``strength=1.0`` there unless you deliberately
        want the two effects to compound.
    seed:
        Seed for the per-texel hemisphere rotation.  The same seed always
        produces the same map.

    Returns
    -------
    np.ndarray
        ``(res, res)`` float32 in ``[0, 1]``; ``1.0`` is unoccluded.  Texels
        that no UV island covers stay exactly ``1.0`` (an AO multiply is then a
        no-op, so background pixels are never darkened).

    Notes
    -----
    When the requested ray count exceeds :data:`MAX_RAYS` the map is computed
    on a coarser internal grid and upsampled; see the module docstring.
    """
    res = int(res)
    if res < 4:
        raise ValueError(f"res must be >= 4, got {res}")
    samples = int(samples)
    if samples < 0:
        raise ValueError(f"samples must be >= 0, got {samples}")

    ones = np.ones((res, res), dtype=np.float32)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.size == 0:
        return ones

    radius = _bounding_radius(vertices)
    max_distance = (
        _DEFAULT_DISTANCE_FRACTION * radius if distance is None else float(distance)
    )
    if not np.isfinite(max_distance) or max_distance <= 0.0:
        max_distance = _DEFAULT_DISTANCE_FRACTION * radius
    if samples == 0 or radius <= 1e-12:
        return ones

    welded_vertices, welded_faces = _weld(vertices, faces)
    if welded_faces.shape[0] == 0:
        return ones
    bvh = _Bvh.build(welded_vertices, welded_faces, leaf_size=_LEAF_SIZE)

    # -- texels at the requested resolution --------------------------------
    texels = _texel_samples(mesh, layout, res)
    full_flat_index = texels[0]
    internal = res
    if texels[0].size * samples > MAX_RAYS:
        # Solve for the largest square grid whose ray count fits the cap.
        factor = int(np.ceil(np.sqrt(texels[0].size * samples / MAX_RAYS)))
        internal = max(8, res // max(factor, 1))
        while internal > 8:
            coarse = _texel_samples(mesh, layout, internal)
            if coarse[0].size * samples <= MAX_RAYS:
                break
            internal = max(8, int(internal * 0.75))
        texels = _texel_samples(mesh, layout, internal)
        _LOG.info(
            "AO bake capped at %d rays: computing %dx%d and upsampling to %dx%d",
            MAX_RAYS,
            internal,
            internal,
            res,
            res,
        )

    flat_index, positions, normals, face_ids = texels
    if flat_index.size == 0 or samples == 0:
        return ones

    # -- deterministic, stratified cosine hemisphere ----------------------
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    rotation = rng.random((flat_index.size, 2))
    tangents, bitangents = _tangent_basis(normals)
    origins = positions + normals * (_SELF_OFFSET * radius)
    directions = _hemisphere_directions(
        tangents, bitangents, normals, rotation, samples
    )
    del rotation, tangents, bitangents

    ray_origins = np.repeat(origins, samples, axis=0).astype(np.float32)
    ray_directions = directions.reshape(-1, 3).astype(np.float32)
    del directions

    hit_distance = _cast_nearest(
        ray_origins,
        ray_directions,
        bvh,
        max_distance=max_distance,
        min_t=_MIN_T * radius,
    )
    del ray_origins, ray_directions

    visibility = np.ones_like(hit_distance, dtype=np.float32)
    hit = np.isfinite(hit_distance)
    if np.any(hit):
        ratio = np.clip(hit_distance[hit] / max_distance, 0.0, 1.0)
        visibility[hit] = _CONTACT_VISIBILITY + (1.0 - _CONTACT_VISIBILITY) * ratio
    raw = visibility.reshape(flat_index.size, samples).mean(axis=1)

    strength_value = float(np.clip(strength, 0.0, 1.0))
    raw = 1.0 - strength_value * (1.0 - raw)
    raw = np.clip(raw, 0.0, 1.0).astype(np.float32)

    ao = np.ones((internal, internal), dtype=np.float32)
    ao.reshape(-1)[flat_index] = raw
    if internal != res:
        valid = np.zeros(internal * internal, dtype=bool)
        valid[flat_index] = True
        islands = _island_map(faces, face_ids, internal, flat_index)
        ao = upsample_ao(
            ao,
            res,
            valid=valid.reshape(internal, internal),
            islands=islands,
        )
        # The upsample fills the atlas gutter from the nearest island.  Reset
        # every texel the UV layout does not actually cover so the documented
        # "background is exactly 1.0" contract survives the upsample.
        covered = np.zeros(res * res, dtype=bool)
        covered[full_flat_index] = True
        ao.reshape(-1)[~covered] = 1.0
    return np.clip(ao, 0.0, 1.0).astype(np.float32)


def apply_ao(
    atlas: Image.Image,
    ao: np.ndarray,
    *,
    strength: float = 0.7,
    coverage: np.ndarray | None = None,
    background: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Multiply an AO map into an RGB atlas.

    The multiplier is ``1 - strength * (1 - ao)`` applied in the atlas's stored
    (sRGB) values, the same order a painter uses when multiplying an AO layer
    in an image editor.  ``strength=0`` returns the input pixels unchanged.

    Parameters
    ----------
    atlas:
        Any PIL image; it is converted to RGB.
    ao:
        ``(H, W)`` float map in ``[0, 1]``, or a square map of another size
        that is upsampled to the atlas resolution with :func:`upsample_ao`.
    strength:
        Composite opacity of the AO, clamped to ``[0, 1]``.
    coverage:
        Optional ``(H, W)`` bool mask, ``True`` where the atlas holds baked
        colour.  When omitted, uniform background texels are detected (see
        below) and left alone; texels whose AO is exactly ``1.0`` are a no-op
        either way.
    background:
        Explicit background colour.  When omitted, the four atlas corner
        pixels are used as the background colour if they all agree, which is
        the case for atlases produced by :meth:`UvBaker.result` (a flat
        dilation border).  A non-uniform atlas has no detected background and
        the whole image is treated as subject.

    Returns
    -------
    PIL.Image.Image
        New ``RGB`` image; the input is not modified.
    """
    from PIL import Image

    if not isinstance(atlas, Image.Image):
        raise TypeError(f"atlas must be a PIL image, got {type(atlas)!r}")

    rgb = np.asarray(atlas.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    ao_map = np.asarray(ao, dtype=np.float32)
    if ao_map.ndim != 2 or ao_map.shape[0] != ao_map.shape[1]:
        raise ValueError(f"ao must be a square (N, N) array, got {ao_map.shape}")
    if ao_map.shape != (height, width):
        if height != width:
            raise ValueError(
                f"ao is {ao_map.shape} but the {width}x{height} atlas is not square"
            )
        ao_map = upsample_ao(ao_map, height)

    ao_map = np.clip(np.nan_to_num(ao_map, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    factor = 1.0 - float(np.clip(strength, 0.0, 1.0)) * (1.0 - ao_map)
    np.clip(factor, 0.0, 1.0, out=factor)

    if coverage is not None:
        mask = np.asarray(coverage, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(
                f"coverage must be {height}x{width}, got {mask.shape}"
            )
    else:
        colour = background if background is not None else _detect_background(rgb)
        if colour is None:
            mask = np.ones((height, width), dtype=bool)
        else:
            bg = np.asarray(colour, dtype=np.float32)
            mask = ~np.all(rgb == bg, axis=-1)

    # AO == 1 is a no-op, so skipping exactly-unoccluded texels keeps the
    # background (and fully lit pixels) bit-identical after the uint8 round
    # trip instead of relying on 1.0 * x rounding back to x.
    mask &= factor < 1.0

    output = rgb.copy()
    output[mask] *= factor[mask, None]
    result = np.clip(np.rint(output), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(result, "RGB")


def upsample_ao(
    ao: np.ndarray,
    size: int,
    *,
    valid: np.ndarray | None = None,
    islands: np.ndarray | None = None,
    sigma: float = 0.06,
) -> np.ndarray:
    """Edge-aware (joint bilateral) upsample of an AO map to ``size``.

    A plain bilinear upsample of a half-resolution AO map is invisible on flat
    surfaces but bleeds dark crease values across UV islands that happen to be
    packed close together.  This routine keeps the crease sharp with two
    independent stops:

    * **Validity** (``valid``): coarse texels outside the UV layout have zero
      weight, so the unwritten gutter between islands cannot carry AO into a
      neighbouring island.  The blend renormalises over the valid neighbours.
    * **Islands** (``islands``): optional integer per-texel island label.  Each
      output pixel takes the label of its dominant (highest bilinear weight)
      valid coarse texel and only samples coarse texels with that same label.
    * **Joint intensity**: neighbour weights are additionally scaled by
      ``exp(-(ao_neighbour - guide)^2 / (2 * sigma^2))`` where ``guide`` is the
      validity-masked bilinear value, so an AO step inside one island (a hard
      crease) is not smeared either.  ``sigma=None`` disables this term.

    Parameters
    ----------
    ao:
        Square ``(N, N)`` coarse map, values in ``[0, 1]``.
    size:
        Output edge length.  Must be ``>= N``; a smaller size raises.
    valid:
        Optional ``(N, N)`` bool coverage mask.  ``None`` treats every texel
        as valid (fine when the AO map is already seamless).
    islands:
        Optional ``(N, N)`` integer island labels.  ``-1`` marks an invalid
        texel (it is ignored even when ``valid`` says otherwise).
    sigma:
        Joint-intensity bandwidth in AO units.  ``0.06`` keeps a 0.2-step
        crease separate while smoothing sampling noise (typically < 0.05).

    Returns
    -------
    np.ndarray
        ``(size, size)`` float32, clipped to ``[0, 1]``.
    """
    source = np.asarray(ao, dtype=np.float32)
    if source.ndim != 2 or source.shape[0] != source.shape[1]:
        raise ValueError(f"ao must be a square (N, N) array, got {source.shape}")
    resolution = int(source.shape[0])
    size = int(size)
    if size < resolution:
        raise ValueError(
            f"cannot upsample {resolution}x{resolution} AO to {size}x{size}"
        )
    if size == resolution:
        return np.clip(source, 0.0, 1.0).astype(np.float32)

    src = np.clip(np.nan_to_num(source, nan=1.0), 0.0, 1.0)
    mask = (
        np.ones((resolution, resolution), dtype=bool)
        if valid is None
        else np.asarray(valid, dtype=bool)
    )
    if mask.shape != src.shape:
        raise ValueError(f"valid must be {resolution}x{resolution}, got {mask.shape}")
    labels = None
    if islands is not None:
        labels = np.asarray(islands, dtype=np.int64)
        if labels.shape != src.shape:
            raise ValueError(
                f"islands must be {resolution}x{resolution}, got {labels.shape}"
            )
        mask = mask & (labels >= 0)

    # Output pixel centre -> continuous source coordinate (texel centres align).
    coordinates = (np.arange(size, dtype=np.float64) + 0.5) * (
        resolution / float(size)
    ) - 0.5
    coordinates = np.clip(coordinates, 0.0, resolution - 1.0)

    out = np.empty((size, size), dtype=np.float32)
    # Row blocks keep the temporaries bounded for 2k/4k atlases.
    block = 128
    for row_start in range(0, size, block):
        row_end = min(row_start + block, size)
        y = coordinates[row_start:row_end]
        x = coordinates
        ys = y[:, None]
        xs = x[None, :]

        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, resolution - 1)
        x1 = np.minimum(x0 + 1, resolution - 1)
        fy = (ys - y0).astype(np.float32)
        fx = (xs - x0).astype(np.float32)

        corners = (
            (y0, x0, (1.0 - fy) * (1.0 - fx)),
            (y0, x1, (1.0 - fy) * fx),
            (y1, x0, fy * (1.0 - fx)),
            (y1, x1, fy * fx),
        )
        weights = np.stack([w for _a, _b, w in corners], axis=2)
        values = np.stack([src[a, b] for a, b, _w in corners], axis=2)
        usable = np.stack([mask[a, b] for a, b, _w in corners], axis=2)
        weights = weights * usable

        weight_sum = weights.sum(axis=2)
        guide = np.divide(
            (weights * values).sum(axis=2),
            weight_sum,
            out=np.ones_like(weight_sum),
            where=weight_sum > 0.0,
        )

        if labels is not None:
            # Dominant valid neighbour: bilinear weight already factors in the
            # validity mask, so argmax picks the nearest covered texel.
            flat = np.argmax(weights, axis=2)
            reference = np.stack(
                [labels[a, b] for a, b, _w in corners], axis=2
            )[
                np.arange(row_end - row_start)[:, None],
                np.arange(size)[None, :],
                flat,
            ]
            for index, (a, b, _w) in enumerate(corners):
                weights[:, :, index] = np.where(
                    labels[a, b] == reference, weights[:, :, index], 0.0
                )

        if sigma is not None:
            bandwidth = max(float(sigma), 1e-6)
            difference = values - guide[:, :, None]
            weights = weights * np.exp(-(difference * difference) / (2.0 * bandwidth * bandwidth))

        total = weights.sum(axis=2)
        blended = np.divide(
            (weights * values).sum(axis=2),
            total,
            out=guide.copy(),
            where=total > 0.0,
        )
        out[row_start:row_end] = blended

    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Texel sampling (mirrors UvBaker.texel_positions)
# ---------------------------------------------------------------------------


def _texel_samples(mesh: MeshData, layout: UvLayout, size: int):
    """World positions, smooth normals and face ids of every covered atlas texel.

    This walks the same atlas-space rasterisation and first-triangle-wins
    deduplication as :meth:`spz_tex.project.UvBaker.texel_positions`, so
    ``flat_index``/``positions`` are exactly what that method returns.  The
    extra outputs (interpolated normal, owning face) are what the hemisphere
    sampling and island labels need.
    """
    baker = UvBaker(mesh, layout, size=size)
    seen = np.zeros(size * size, dtype=bool)
    indices: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    faces: list[np.ndarray] = []

    for face in baker._raster_faces:
        flat, bary = baker._face_samples(int(face))
        if flat.size == 0:
            continue
        select = ~seen[flat]
        if not select.any():
            continue
        chosen = flat[select].astype(np.int64)
        seen[chosen] = True
        weights = bary[select]
        indices.append(flat[select])
        positions.append(weights @ baker._tri_pos[face])
        normals.append(weights @ baker._tri_nrm[face])
        faces.append(np.full(chosen.size, int(face), dtype=np.int32))

    if not indices:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    normal = np.concatenate(normals).astype(np.float64)
    lengths = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(
        normal,
        np.maximum(lengths, 1e-12),
        out=np.zeros_like(normal),
        where=lengths > 1e-12,
    )
    return (
        np.concatenate(indices).astype(np.int64),
        np.concatenate(positions).astype(np.float64),
        normal,
        np.concatenate(faces),
    )


def _bounding_radius(vertices: np.ndarray) -> float:
    centroid = vertices.mean(axis=0)
    radius = float(np.linalg.norm(vertices - centroid, axis=1).max())
    return radius if np.isfinite(radius) and radius > 1e-12 else 1.0


def _weld(vertices: np.ndarray, faces: np.ndarray):
    """Weld vertices on rounded position and remap faces, dropping degenerates.

    ``MeshData`` is split at UV seams and hard edges, so the same world position
    can be several vertices.  AO only cares about geometry, and a welded copy
    removes the duplicate triangles' edges from the BVH (a small but free win).
    """
    keys = np.round(vertices, 6)
    welded, inverse = np.unique(keys, axis=0, return_inverse=True)
    remapped = np.asarray(inverse).reshape(-1)[faces]
    keep = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 0] != remapped[:, 2])
    )
    return welded, remapped[keep]


def _face_islands(faces: np.ndarray) -> np.ndarray:
    """Union-find over faces that share an edge -> per-face UV island label.

    ``load_mesh`` splits vertices at UV seams, so a UV seam is also a topology
    split and faces across it can never be unioned by this walk.  A hard normal
    split (no UV seam) also separates clusters, which is harmless: AO across a
    hard crease *should* stay crisp, and the bilateral term would stop it
    anyway.
    """
    face_count = faces.shape[0]
    parent = np.arange(face_count, dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    half_edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    owner = np.tile(np.arange(face_count, dtype=np.int64), 3)
    low = half_edges.min(axis=1).astype(np.int64)
    high = half_edges.max(axis=1).astype(np.int64)
    width = int(max(faces.max(initial=0) + 1, 1))
    keys = low * width + high
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    ends = np.r_[starts[1:], sorted_keys.size]
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        members = owner[order[start:end]]
        root = find(int(members[0]))
        for member in members[1:]:
            other = find(int(member))
            if other != root:
                parent[other] = root

    roots = np.fromiter(
        (find(index) for index in range(face_count)),
        dtype=np.int64,
        count=face_count,
    )
    _unique, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def _island_map(
    faces: np.ndarray,
    face_ids: np.ndarray,
    size: int,
    flat_index: np.ndarray,
) -> np.ndarray:
    """Per-texel island label for the coarse AO grid (``-1`` outside the UVs)."""
    labels = _face_islands(faces)
    island = np.full(size * size, -1, dtype=np.int32)
    island[flat_index] = labels[face_ids]
    return island.reshape(size, size)


# ---------------------------------------------------------------------------
# Hemisphere sampling
# ---------------------------------------------------------------------------


def _tangent_basis(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal tangent/bitangent pair per normal (Duff et al. choice)."""
    helper = np.where(
        np.abs(normals[:, 0:1]) < 0.9,
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    tangent = np.cross(helper, normals)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    bitangent = np.cross(normals, tangent)
    return tangent, bitangent


def _hemisphere_directions(
    tangent: np.ndarray,
    bitangent: np.ndarray,
    normal: np.ndarray,
    rotation: np.ndarray,
    samples: int,
) -> np.ndarray:
    """``(N, samples, 3)`` cosine-weighted directions around each normal.

    A stratified base set (``u1`` on a jittered regular grid, ``u2`` on a
    golden-ratio ladder) is rotated per texel by the seeded ``rotation``
    (Cranley-Patterson).  That keeps the directions deterministic for a seed,
    decorrelated between neighbouring texels, and much lower variance than 16
    independent random pairs.
    """
    count = tangent.shape[0]
    result = np.empty((count, samples, 3), dtype=np.float32)
    stratified = (np.arange(samples) + 0.5) / samples
    angle = (np.arange(samples) * _GOLDEN) % 1.0
    for index in range(samples):
        u1 = (stratified[index] + rotation[:, 0]) % 1.0
        u2 = (angle[index] + rotation[:, 1]) % 1.0
        radius = np.sqrt(u1)
        theta = 2.0 * np.pi * u2
        local_x = radius * np.cos(theta)
        local_y = radius * np.sin(theta)
        local_z = np.sqrt(np.maximum(0.0, 1.0 - u1))
        result[:, index] = (
            tangent * local_x[:, None]
            + bitangent * local_y[:, None]
            + normal * local_z[:, None]
        )
    return result


# ---------------------------------------------------------------------------
# BVH ray casting
# ---------------------------------------------------------------------------


class _Bvh:
    """Median-split binary BVH over triangles, stored as flat numpy arrays."""

    __slots__ = ("bounds_max", "bounds_min", "count", "left", "order", "right", "start", "triangles")

    def __init__(self, bounds_min, bounds_max, left, right, start, count, order, triangles):
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.left = left
        self.right = right
        self.start = start
        self.count = count
        self.order = order
        self.triangles = triangles

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, leaf_size: int = 24) -> _Bvh:
        triangles = np.asarray(vertices, dtype=np.float64)[faces]
        tri_min = triangles.min(axis=1)
        tri_max = triangles.max(axis=1)
        centroids = triangles.mean(axis=1)
        face_count = faces.shape[0]
        order = np.arange(face_count, dtype=np.int64)

        bounds_min: list[np.ndarray] = []
        bounds_max: list[np.ndarray] = []
        left: list[int] = []
        right: list[int] = []
        start: list[int] = []
        count: list[int] = []

        def add_leaf_or_node(begin: int, end: int) -> int:
            node = len(count)
            bounds_min.append(tri_min[order[begin:end]].min(axis=0))
            bounds_max.append(tri_max[order[begin:end]].max(axis=0))
            left.append(-1)
            right.append(-1)
            start.append(begin)
            count.append(end - begin)
            return node

        def recurse(begin: int, end: int) -> int:
            node = add_leaf_or_node(begin, end)
            if end - begin <= leaf_size:
                return node
            points = centroids[order[begin:end]]
            extent = points.max(axis=0) - points.min(axis=0)
            axis = int(np.argmax(extent))
            if extent[axis] <= 1e-12:
                return node
            local = np.argsort(points[:, axis], kind="stable")
            order[begin:end] = order[begin:end][local]
            middle = begin + (end - begin) // 2
            left[node] = recurse(begin, middle)
            right[node] = recurse(middle, end)
            count[node] = 0
            return node

        recurse(0, face_count)
        return cls(
            np.asarray(bounds_min, dtype=np.float32),
            np.asarray(bounds_max, dtype=np.float32),
            np.asarray(left, dtype=np.int32),
            np.asarray(right, dtype=np.int32),
            np.asarray(start, dtype=np.int64),
            np.asarray(count, dtype=np.int64),
            order.astype(np.int64),
            triangles.astype(np.float32),
        )


def _cast_nearest(
    origins: np.ndarray,
    directions: np.ndarray,
    bvh: _Bvh,
    *,
    max_distance: float,
    min_t: float,
) -> np.ndarray:
    """Nearest hit distance per ray, ``inf`` where no triangle is hit.

    Vectorised packet traversal: every BVH node is visited once with the index
    array of rays whose slab test passed for that node's box.  Leaves run the
    Moller-Trumbore triangle test for all their faces against their ray block at
    once, which keeps the Python loop at ``O(nodes)`` rather than ``O(rays)``.
    """
    ray_count = origins.shape[0]
    nearest = np.full(ray_count, np.inf, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = (1.0 / directions).astype(np.float32)
    inverse[~np.isfinite(inverse)] = 1e12

    bounds_min = bvh.bounds_min
    bounds_max = bvh.bounds_max
    triangles = bvh.triangles
    p0 = triangles[:, 0]
    e1 = triangles[:, 1] - p0
    e2 = triangles[:, 2] - p0
    max_distance = float(max_distance)
    min_t = float(min_t)

    def visit(node: int, index: np.ndarray) -> None:
        if index.size == 0:
            return
        low = bounds_min[node]
        high = bounds_max[node]
        ray_origin = origins[index]
        ray_inverse = inverse[index]
        t1 = (low - ray_origin) * ray_inverse
        t2 = (high - ray_origin) * ray_inverse
        near = np.minimum(t1, t2).max(axis=1)
        far = np.maximum(t1, t2).min(axis=1)
        keep = (far >= np.maximum(near, min_t)) & (near <= max_distance)
        if not keep.any():
            return
        index = index[keep]

        face_count = int(bvh.count[node])
        if face_count == 0:
            visit(int(bvh.left[node]), index)
            visit(int(bvh.right[node]), index)
            return

        faces = bvh.order[bvh.start[node] : bvh.start[node] + face_count]
        block_p0 = p0[faces][None, :, :]
        block_e1 = e1[faces][None, :, :]
        block_e2 = e2[faces][None, :, :]

        for begin in range(0, index.size, _RAY_BLOCK):
            block = index[begin : begin + _RAY_BLOCK]
            direction = directions[block][:, None, :]
            origin = origins[block][:, None, :]
            # h = direction x e2, component-wise (np.cross is markedly slower
            # for these small broadcast packets).
            hx = direction[..., 1] * block_e2[..., 2] - direction[..., 2] * block_e2[..., 1]
            hy = direction[..., 2] * block_e2[..., 0] - direction[..., 0] * block_e2[..., 2]
            hz = direction[..., 0] * block_e2[..., 1] - direction[..., 1] * block_e2[..., 0]
            determinant = hx * block_e1[..., 0] + hy * block_e1[..., 1] + hz * block_e1[..., 2]
            valid = np.abs(determinant) > 1e-12
            if not valid.any():
                continue
            inverse_det = np.zeros_like(determinant)
            np.divide(1.0, determinant, out=inverse_det, where=valid)

            sx = origin[..., 0] - block_p0[..., 0]
            sy = origin[..., 1] - block_p0[..., 1]
            sz = origin[..., 2] - block_p0[..., 2]
            u = inverse_det * (sx * hx + sy * hy + sz * hz)

            qx = sy * block_e1[..., 2] - sz * block_e1[..., 1]
            qy = sz * block_e1[..., 0] - sx * block_e1[..., 2]
            qz = sx * block_e1[..., 1] - sy * block_e1[..., 0]
            v = inverse_det * (direction[..., 0] * qx + direction[..., 1] * qy + direction[..., 2] * qz)
            distance = inverse_det * (qx * block_e2[..., 0] + qy * block_e2[..., 1] + qz * block_e2[..., 2])

            hit = (
                valid
                & (u >= 0.0)
                & (u <= 1.0)
                & (v >= 0.0)
                & (u + v <= 1.0)
                & (distance > min_t)
                & (distance < max_distance)
            )
            if not hit.any():
                continue
            rows, _cols = np.nonzero(hit)
            values = distance[rows, _cols]
            ray_ids = block[rows]
            closer = values < nearest[ray_ids]
            if closer.any():
                nearest[ray_ids[closer]] = values[closer]

    visit(0, np.arange(ray_count, dtype=np.int64))
    return nearest


def _detect_background(rgb: np.ndarray) -> tuple[int, int, int] | None:
    """Return the flat border colour of an atlas, if it has one.

    Only the four corners are inspected: a dilated bake leaves a uniform border
    and a fully painted atlas does not, which is exactly the distinction
    :func:`apply_ao` needs.  Requiring all four to agree avoids mistaking a
    texture's dominant colour for a backdrop.
    """
    corners = (rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1])
    first = corners[0]
    if all(np.array_equal(first, other) for other in corners[1:]):
        return tuple(int(value) for value in first)
    return None
