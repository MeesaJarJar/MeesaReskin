"""Mesh loading, UV-atlas layout and asset export.

This module is the first stage of the pipeline.  It turns an arbitrary mesh
file into a :class:`spz_tex.types.MeshData` with *strictly per-vertex* UVs,
derives an atlas layout for (possibly UDIM-tiled) UVs, and writes textured
GLB / OBJ output that round-trips through ``trimesh``.

Conventions
-----------
World space
    Y-up, right-handed (glTF).  :func:`load_mesh` normalises the model to a
    unit bounding sphere centred on the origin (roughly 2 units across), so
    the renderer and baker may assume ``|v| <= 1``.

UV space
    *Model* UVs follow the glTF/OBJ convention: origin bottom-left, ``v``
    grows upwards.  :class:`AtlasUvLayout.map_uv` returns atlas UVs in the same
    convention, so they can be written into GLB/OBJ verbatim.  PIL image rows
    count from the top instead, therefore the bake must address the atlas with
    :meth:`AtlasUvLayout.map_uv_image` (``v`` already flipped) and use
    ``row = v * height``, ``col = u * width``.

Normalisation and exports
    ``load_mesh(normalize=True)`` normalises **in place**: the returned
    :class:`MeshData` holds normalised vertices, and :func:`export_glb` /
    :func:`export_obj` write exactly those normalised vertices.  The applied
    transform is recorded on the returned object as ``mesh.normalization``
    (a ``(4, 4)`` float64 matrix applied to column vectors) so original
    coordinates can be recovered with :func:`denormalize_vertices`; the
    untouched source file is always available via ``mesh.original_bytes`` and
    ``mesh.source_path``.

Normals
    Hard edges are part of the authored asset, not noise: a box has six face
    normals, a bag has creased seams and buckles.  ``load_mesh`` therefore
    keeps them:

    * **Source provides normals.**  Vertices are un-welded on the full
      ``(position, uv, normal)`` corner tuple (each component rounded to
      ``1e-4`` before uniquing so floating-point noise cannot explode the
      vertex count) and the file's normals are written to the result verbatim
      (renormalised only).  A position shared by two hard edges therefore gets
      two vertices with two normals, exactly like the source file.
    * **Source provides no normals.**  Normals are synthesised with a
      crease-aware computation: face normals are accumulated across an edge
      only when the dihedral angle between its two faces is below
      :data:`DEFAULT_CREASE_ANGLE_DEG` (40 degrees).  Vertices are un-welded on
      the resulting per-corner normal as well, so creases become real splits
      instead of being averaged away.  Within a smooth region this reduces to
      the ordinary area-weighted smooth normal.

    :func:`compute_vertex_normals` keeps its public ``(vertices, faces)``
    contract; the optional ``crease_angle_deg`` parameter switches it to the
    crease-aware variant.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .types import MeshData, UvLayout, UvLayoutError

__all__ = [
    "DEFAULT_CREASE_ANGLE_DEG",
    "AtlasUvLayout",
    "GeometryError",
    "MissingUvError",
    "build_uv_layout",
    "compute_vertex_normals",
    "denormalize_vertices",
    "derive_pbr_maps",
    "export_glb",
    "export_obj",
    "export_pbr_maps",
    "export_texture_manifest",
    "export_udim_files",
    "load_mesh",
    "mesh_data_from_trimesh",
    "save_texture",
    "udim_index",
]

#: Dihedral angle (degrees) above which a source without authored normals is
#: treated as having a hard edge.  40 degrees keeps a slightly rounded bevel
#: smooth while splitting box corners, bag seams and buckle rims.
DEFAULT_CREASE_ANGLE_DEG = 40.0

#: Position/UV/normal components are rounded to this many decimal places before
#: un-welding, so float noise in the source cannot split a shared corner.
_UNWELD_DECIMALS = 4

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class GeometryError(RuntimeError):
    """Raised when a mesh cannot be loaded, laid out or exported."""


class MissingUvError(GeometryError):
    """Raised when a mesh carries no texture coordinates."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_path(path: str | os.PathLike[str]) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _corner_uvs(part: "_Part") -> np.ndarray:
    """Return UVs expanded to one entry per face corner, shape ``(3F, 2)``."""
    uv = part.uv
    if part.corner_uv:
        return np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return np.asarray(uv, dtype=np.float64)[np.asarray(part.faces).reshape(-1)]


class _Part:
    """One geometry contributed by the source file (scene node or mesh)."""

    __slots__ = ("corner_uv", "faces", "label", "normals", "uv", "vertices")

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        uv: np.ndarray | None,
        label: str = "",
        normals: np.ndarray | None = None,
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self.uv = None if uv is None else np.asarray(uv, dtype=np.float64)
        if self.uv is not None:
            if self.uv.ndim != 2 or self.uv.shape[1] < 2:
                raise MissingUvError(
                    f"{label or 'mesh'}: unsupported UV array shape {self.uv.shape}"
                )
            self.uv = self.uv[:, :2]
        # trimesh always produces per-vertex UVs, but a (3F, 2) array is also
        # accepted so badly-authored sources do not silently lose their UVs.
        self.corner_uv = (
            self.uv is not None
            and self.uv.shape[0] == self.faces.shape[0] * 3
            and self.uv.shape[0] != self.vertices.shape[0]
        )
        self.normals = None
        if normals is not None:
            candidate = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
            if (
                candidate.shape == self.vertices.shape
                and np.all(np.isfinite(candidate))
                and np.any(np.linalg.norm(candidate, axis=1) > 1e-9)
            ):
                self.normals = candidate
        self.label = label


def _part_from_mesh(mesh: trimesh.Trimesh, label: str) -> _Part:
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    if uv is None:
        material = getattr(mesh.visual, "material", None)
        uv = getattr(material, "uv", None)

    # ``trimesh.load(..., force="scene", process=False)`` keeps normals parsed
    # from the file in the mesh cache.  Accessing ``mesh.vertex_normals`` would
    # *compute* smooth normals for a source that has none, so the cache (not the
    # property) is the only reliable signal for "the file authored normals".
    normals = None
    cache = getattr(mesh, "_cache", None)
    authored = False
    if cache is not None:
        try:
            authored = "vertex_normals" in cache
        except TypeError:  # pragma: no cover - non-trimesh cache-alike
            authored = bool(getattr(cache, "cache", {}).get("vertex_normals") is not None)
    if authored:
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    return _Part(mesh.vertices, mesh.faces, uv, label, normals=normals)


def _collect_parts(loaded: object, label: str) -> list[_Part]:
    """Flatten whatever ``trimesh.load`` returned into a list of parts."""
    if isinstance(loaded, trimesh.Trimesh):
        return [_part_from_mesh(loaded, label)]
    if isinstance(loaded, trimesh.Scene):
        parts: list[_Part] = []
        for node in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph.get(node)
            geom = loaded.geometry[geom_name]
            part = _part_from_mesh(geom, f"{label}:{geom_name}")
            matrix = np.asarray(transform, dtype=np.float64)
            part.vertices = trimesh.transform_points(part.vertices, matrix)
            if part.normals is not None:
                # Normals transform by the inverse transpose; a mirror or a
                # non-uniform node scale would otherwise shear them.
                try:
                    normal_matrix = np.linalg.inv(matrix[:3, :3]).T
                except np.linalg.LinAlgError:  # pragma: no cover - singular node
                    normal_matrix = matrix[:3, :3]
                transformed = part.normals @ normal_matrix.T
                lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
                part.normals = transformed / np.maximum(lengths, 1e-12)
            parts.append(part)
        return parts
    if isinstance(loaded, (list, tuple)):
        parts = []
        for index, item in enumerate(loaded):
            parts.extend(_collect_parts(item, f"{label}#{index}"))
        return parts
    raise GeometryError(f"{label}: unsupported object returned by trimesh: {type(loaded)!r}")


def _no_uv_message(label: str) -> str:
    return (
        f"{label} has no UV coordinates, but spz_tex bakes into a UV atlas and "
        "therefore needs a per-vertex UV map.\n"
        "Unwrap the model first, for example:\n"
        "  * Blender:  blender -b model.fbx --python unwrap_and_export.py\n"
        "              (Smart UV Project -> File > Export > Wavefront OBJ/glTF)\n"
        "  * xatlas:   pip install xatlas  (or use the 'xatlas' remesher in your DCC)\n"
        "Then re-run spz-tex on the unwrapped file."
    )


# ---------------------------------------------------------------------------
# Normals
# ---------------------------------------------------------------------------


def _face_cross(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unnormalised face normals ``(F, 3)``; length is twice the face area."""
    tri = vertices[faces]
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def _unit_or_zero(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def _crease_corner_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float = DEFAULT_CREASE_ANGLE_DEG,
) -> np.ndarray:
    """Area-weighted normals per face corner, split at creases.

    Two faces sharing an edge contribute to the same smooth region only when
    their dihedral angle is below ``crease_angle_deg``.  Every face corner
    receives the summed (area-weighted) normal of the smoothing cluster it
    belongs to, so gluing corners back together at a shared position yields
    hard edges wherever the angle test fails.

    Parameters
    ----------
    vertices:
        ``(V, 3)`` positions, welded by position.
    faces:
        ``(F, 3)`` triangle indices.
    crease_angle_deg:
        Threshold in degrees.  ``180`` merges everything (fully smooth);
        ``0`` splits every edge.

    Returns
    -------
    ``(3F, 3)`` float32 unit normals ordered like ``faces.reshape(-1)``.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    face_count = f.shape[0]
    corner_count = face_count * 3
    if corner_count == 0:
        return np.zeros((0, 3), dtype=np.float32)

    weighted = _face_cross(v, f)
    unit_face = _unit_or_zero(weighted)
    corner_ids = np.arange(corner_count, dtype=np.int64)
    vertex_of_corner = f.reshape(-1)

    # Union-find over face corners.  Corners are only ever merged through a
    # smooth *edge*, which is what keeps two fans that merely touch at a vertex
    # in separate clusters (the usual "no smoothing across a bow-tie" rule).
    parent = np.arange(corner_count, dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(a: np.ndarray | int, b: np.ndarray | int) -> None:
        root_a = find(int(a))
        root_b = find(int(b))
        if root_a != root_b:
            parent[root_b] = root_a

    next_corner = np.roll(corner_ids.reshape(-1, 3), -1, axis=1).reshape(-1)
    here_vertex = vertex_of_corner
    next_vertex = vertex_of_corner[next_corner]

    low = np.minimum(here_vertex, next_vertex)
    high = np.maximum(here_vertex, next_vertex)
    edge_key = low * max(int(v.shape[0]), 1) + high
    order = np.argsort(edge_key, kind="stable")
    keys = edge_key[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], keys.size]
    cosine = math.cos(math.radians(float(crease_angle_deg)))

    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        incident = order[start:end]
        incident_faces = incident // 3
        smooth = True
        first = int(incident_faces[0])
        for other in incident_faces[1:]:
            if float(np.dot(unit_face[first], unit_face[other])) < cosine:
                smooth = False
                break
        if not smooth:
            continue
        # Union the corners that sit on the same shared vertex.  For a normal
        # manifold edge that is exactly the pair at each endpoint.
        corners = np.concatenate([incident, next_corner[incident]])
        verts = vertex_of_corner[corners]
        for vertex in np.unique(verts):
            members = corners[verts == vertex]
            base = int(members[0])
            for other in members[1:]:
                union(base, int(other))

    roots = np.fromiter(
        (find(index) for index in range(corner_count)),
        dtype=np.int64,
        count=corner_count,
    )
    cluster_sums = np.zeros((corner_count, 3), dtype=np.float64)
    face_of_corner = corner_ids // 3
    for axis in range(3):
        cluster_sums[:, axis] = np.bincount(
            roots,
            weights=weighted[face_of_corner, axis],
            minlength=corner_count,
        )
    corner_normals = cluster_sums[roots]
    lengths = np.linalg.norm(corner_normals, axis=1, keepdims=True)
    bad = lengths[:, 0] < 1e-12
    if np.any(bad):
        # A cluster can cancel out (opposing winding) or contain only
        # degenerate faces; fall back to the face normal, then radially.
        corner_normals[bad] = unit_face[face_of_corner[bad]]
        lengths = np.linalg.norm(corner_normals, axis=1, keepdims=True)
        still_bad = lengths[:, 0] < 1e-12
        if np.any(still_bad):
            radial = _unit_or_zero(
                v[vertex_of_corner[still_bad]]
                - v.mean(axis=0, keepdims=True)
            )
            corner_normals[still_bad] = radial
            lengths = np.linalg.norm(corner_normals, axis=1, keepdims=True)
    return (corner_normals / np.maximum(lengths, 1e-12)).astype(np.float32)


def compute_vertex_normals(
    vertices: np.ndarray, faces: np.ndarray, crease_angle_deg: float | None = None
) -> np.ndarray:
    """Area-weighted vertex normals, unit length.

    Each triangle contributes its (unnormalised) cross product, whose length is
    twice the triangle area, so large triangles dominate the average.  Vertices
    that are not referenced by any face, and degenerate configurations, fall
    back to the radial direction from the mesh centroid, then ``+Y``.

    Parameters
    ----------
    vertices:
        ``(V, 3)`` positions.
    faces:
        ``(F, 3)`` triangle indices.
    crease_angle_deg:
        Optional crease threshold.  ``None`` (the default) keeps the original
        fully smooth behaviour.  When given, face normals are accumulated only
        across edges whose dihedral angle is below the threshold, and each
        vertex receives the normal of its largest smoothing cluster.  Note that
        a ``(V, 3)`` array cannot represent two normals for one shared vertex:
        callers that need true hard edges should split vertices at creases
        first (``load_mesh`` does exactly that).

    Returns
    -------
    ``(V, 3)`` float32 unit normals.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    count = v.shape[0]
    if count == 0 or f.size == 0:
        return np.zeros((count, 3), dtype=np.float32)

    if crease_angle_deg is not None:
        normals = np.zeros((count, 3), dtype=np.float64)
        corner_normals = _crease_corner_normals(v, f, crease_angle_deg)
        corner_areas = np.repeat(np.linalg.norm(_face_cross(v, f), axis=1), 3)
        vertex_of_corner = f.reshape(-1)

        # The largest-area corner of each vertex represents it; the remaining
        # clusters only exist because the caller has not split yet.
        order = np.argsort(corner_areas, kind="stable")[::-1]
        verts_sorted = vertex_of_corner[order]
        chosen = np.full(count, -1, dtype=np.int64)
        _, first = np.unique(verts_sorted, return_index=True)
        chosen[verts_sorted[first]] = order[first]
        referenced = chosen >= 0
        normals[referenced] = corner_normals[chosen[referenced]]
        return _finish_normals(normals, v, referenced)

    weighted = _face_cross(v, f)
    corner_index = f.reshape(-1)
    contributions = np.repeat(weighted, 3, axis=0)
    normals = np.zeros((count, 3), dtype=np.float64)
    for axis in range(3):
        normals[:, axis] = np.bincount(
            corner_index, weights=contributions[:, axis], minlength=count
        )
    return _finish_normals(normals, v, np.ones(count, dtype=bool))


def _finish_normals(
    normals: np.ndarray, vertices: np.ndarray, referenced: np.ndarray
) -> np.ndarray:
    """Normalise, substituting radial (then ``+Y``) for zero-length entries."""
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normalized = normals / np.maximum(lengths, 1e-12)
    fallback_needed = ~referenced | (lengths[:, 0] < 1e-12)
    if np.any(fallback_needed):
        radial = vertices - vertices.mean(axis=0, keepdims=True)
        radial_lengths = np.linalg.norm(radial, axis=1, keepdims=True)
        fallback = radial / np.maximum(radial_lengths, 1e-12)
        fallback[radial_lengths[:, 0] < 1e-12] = (0.0, 1.0, 0.0)
        normalized[fallback_needed] = fallback[fallback_needed]
    return normalized.astype(np.float32)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_mesh(
    path: str | os.PathLike[str], normalize: bool = True
) -> MeshData:
    """Load a mesh file into a :class:`MeshData` with per-vertex UVs.

    Vertices are un-welded on the full ``(position, uv, normal)`` corner tuple
    (each component rounded to ``1e-4`` before uniquing), ``np.unique`` assigns
    one vertex per distinct tuple, and faces are remapped.  This guarantees
    ``mesh.uvs.shape == (mesh.vertex_count, 2)``, which every downstream stage
    relies on, while *keeping* the source's authored hard edges: a position
    shared by two different normals yields two vertices.

    When the source provides no normals, a crease-aware normal is synthesised
    first (:data:`DEFAULT_CREASE_ANGLE_DEG`, 40 degrees) and the same unweld is
    performed on it, so box corners and bag seams stay sharp instead of being
    averaged into a smooth blob.  Degenerate faces (two identical corners) are
    dropped.

    When ``normalize`` is true the vertex centroid is moved to the origin and
    the model is uniformly scaled so its bounding sphere has radius ``1.0``.
    The transform is applied **in place** (the returned mesh is normalised and
    is what :func:`export_glb` / :func:`export_obj` will write); the matrix is
    additionally attached as ``mesh.normalization`` and the raw file bytes are
    kept in ``mesh.original_bytes``.

    Parameters
    ----------
    path:
        Any file format trimesh supports (OBJ, GLB, PLY, STL, ...).  Read-only.
    normalize:
        Normalise to the origin / unit radius.

    Raises
    ------
    MissingUvError
        The mesh (or one geometry inside the scene) has no UV coordinates.
    GeometryError
        The file cannot be read or yields no usable triangles.
    """
    src = _as_path(path)
    label = src.name or str(src)
    if not src.exists():
        raise GeometryError(f"mesh file not found: {src}")
    try:
        original_bytes = src.read_bytes()
    except OSError as exc:  # pragma: no cover - permissions / handles
        raise GeometryError(f"cannot read {src}: {exc}") from exc

    try:
        # ``force="scene", process=False`` matters: trimesh's mesh-processing
        # path merges vertices and throws the file's authored normals away.
        loaded = trimesh.load(str(src), force="scene", process=False)
    except Exception as exc:  # trimesh raises a wide variety of errors
        raise GeometryError(f"trimesh could not load {label}: {exc}") from exc

    parts = _collect_parts(loaded, label)
    # Drop empty geometry (trimesh happily returns 0-face meshes for junk files)
    # so a garbage file reports "no geometry" rather than "no UVs".
    parts = [p for p in parts if p.faces.size > 0 and p.vertices.size > 0]
    if not parts:
        raise GeometryError(f"{label}: file contains no geometry")

    missing = [p for p in parts if p.uv is None]
    if missing:
        raise MissingUvError(_no_uv_message(missing[0].label or label))

    return _mesh_data_from_parts(
        parts,
        src=src,
        label=label,
        original_bytes=original_bytes,
        normalize=normalize,
    )


def _mesh_data_from_parts(
    parts: list[_Part],
    *,
    src: Path | None,
    label: str,
    original_bytes: bytes | None,
    normalize: bool,
    name: str | None = None,
) -> MeshData:
    """Turn parsed parts into a :class:`MeshData` (shared by every loader)."""
    missing = [p for p in parts if p.uv is None]
    if missing:
        raise MissingUvError(_no_uv_message(missing[0].label or label))
    pos_corner = np.concatenate(
        [p.vertices[p.faces.reshape(-1)] for p in parts], axis=0
    )
    uv_corner = np.concatenate([_corner_uvs(p) for p in parts], axis=0)
    if uv_corner.shape[0] != pos_corner.shape[0]:
        raise MissingUvError(
            f"{label}: UV count does not match face corners "
            f"({uv_corner.shape[0]} UVs for {pos_corner.shape[0]} corners)"
        )
    if not np.all(np.isfinite(uv_corner)):
        raise MissingUvError(f"{label}: UVs contain NaN or infinite values")

    # -- per-corner normals -------------------------------------------------
    # A source that authors normals wins outright: its hard edges are
    # deliberate.  A source that does not gets crease-aware normals computed on
    # the position-welded topology, which load_mesh then splits along.
    authored = all(part.normals is not None for part in parts)
    if authored:
        normal_corner = np.concatenate(
            [
                part.normals[part.faces.reshape(-1)]  # type: ignore[index]
                for part in parts
            ],
            axis=0,
        )
    else:
        welded_pos, position_inverse = np.unique(
            pos_corner, axis=0, return_inverse=True
        )
        welded_faces = np.asarray(position_inverse).reshape(-1, 3)
        normal_corner = np.asarray(
            _crease_corner_normals(
                welded_pos, welded_faces, DEFAULT_CREASE_ANGLE_DEG
            ),
            dtype=np.float64,
        )

    # -- un-weld on (position, uv, normal) ---------------------------------
    stacked = np.concatenate([pos_corner, uv_corner, normal_corner], axis=1)
    # Round only the dedupe key; the kept rows retain the source's precision.
    keys = np.round(stacked, _UNWELD_DECIMALS)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    rows = stacked[first]
    faces = inverse.reshape(-1, 3)

    keep = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[keep]
    if faces.size == 0:
        raise GeometryError(f"{label}: mesh has no non-degenerate triangles")

    vertices = rows[:, :3]
    uvs = rows[:, 3:5]
    normals = _finish_normals(
        np.array(rows[:, 5:8], dtype=np.float64),
        vertices,
        np.ones(vertices.shape[0], dtype=bool),
    )

    mesh = MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs.astype(np.float32),
        normals=normals,
        source_path=src,
        name=name or (src.stem if src is not None and src.stem else "model"),
        original_bytes=original_bytes,
    )

    if normalize:
        _normalize_in_place(mesh)

    return mesh


def mesh_data_from_trimesh(
    mesh: trimesh.Trimesh,
    *,
    source_path: str | os.PathLike[str] | None = None,
    name: str | None = None,
    original_bytes: bytes | None = None,
    normalize: bool = True,
    label: str | None = None,
) -> MeshData:
    """Build a :class:`MeshData` from an in-memory trimesh.

    Behaves like :func:`load_mesh` after parsing: it requires per-vertex (or
    per-corner) UVs, un-welds on ``(position, uv, normal)``, synthesises
    crease-aware normals when the source carries none, and normalises.

    Added for :mod:`spz_tex.ingest`, which unwraps UV-less meshes and
    reconstructs point clouds entirely in memory; an OBJ round-trip would be
    prohibitively slow (and lossy) for multi-million-face meshes.
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise GeometryError(f"expected a trimesh.Trimesh, got {type(mesh)!r}")
    src = None if source_path is None else _as_path(source_path)
    resolved_label = label or (src.name if src is not None else "mesh")
    parts = [
        part
        for part in _collect_parts(mesh, resolved_label)
        if part.faces.size > 0 and part.vertices.size > 0
    ]
    if not parts:
        raise GeometryError(f"{resolved_label}: file contains no geometry")
    return _mesh_data_from_parts(
        parts,
        src=src,
        label=resolved_label,
        original_bytes=original_bytes,
        normalize=normalize,
        name=name,
    )


def _normalize_in_place(mesh: MeshData) -> None:
    """Centre on the vertex centroid and scale to a unit bounding sphere."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    centroid = vertices.mean(axis=0)
    radius = (
        float(np.linalg.norm(vertices - centroid, axis=1).max())
        if len(vertices)
        else 0.0
    )
    scale = 1.0 / radius if radius > 1e-12 else 1.0

    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = matrix[1, 1] = matrix[2, 2] = scale
    matrix[:3, 3] = -scale * centroid

    # A uniform scale plus a translation cannot shear, so the existing normals
    # stay correct (they are already unit length).
    mesh.vertices = (vertices * scale + matrix[:3, 3]).astype(np.float32)

    # ``MeshData`` is a plain dataclass without ``__slots__``; attaching the
    # transform keeps types.py untouched while letting callers undo it.
    mesh.normalization = matrix  # type: ignore[attr-defined]


def denormalize_vertices(
    vertices: np.ndarray, mesh_or_matrix: MeshData | np.ndarray
) -> np.ndarray:
    """Undo the normalisation applied by :func:`load_mesh`.

    Parameters
    ----------
    vertices:
        Vertices in normalised space.
    mesh_or_matrix:
        A mesh returned by :func:`load_mesh` (its ``normalization`` attribute is
        used) or the matrix itself.

    Returns
    -------
    ``(V, 3)`` float32 vertices in the original file's coordinate space.
    """
    if isinstance(mesh_or_matrix, MeshData):
        matrix = getattr(mesh_or_matrix, "normalization", None)
        if matrix is None:
            return np.asarray(vertices, dtype=np.float32)
    else:
        matrix = np.asarray(mesh_or_matrix, dtype=np.float64)
    inv = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    v = np.asarray(vertices, dtype=np.float64)
    out = v @ inv[:3, :3].T + inv[:3, 3]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# UV layout
# ---------------------------------------------------------------------------


def udim_index(tile_u: int, tile_v: int) -> int:
    """Return the UDIM number for a (column, row) tile, e.g. ``(1, 0) -> 1002``."""
    if tile_u < 0 or tile_v < 0:
        raise UvLayoutError(
            f"negative UV tiles are not supported (got tile {tile_u}, {tile_v})"
        )
    return 1001 + int(tile_u) + 10 * int(tile_v)


def _tile_coordinates(uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer ``(u, v)`` tile per UV, with exact boundaries in the lower tile."""
    u = uvs[:, 0]
    v = uvs[:, 1]
    tile_u = np.floor(u)
    tile_v = np.floor(v)
    tile_u = np.where((u == tile_u) & (tile_u > 0), tile_u - 1.0, tile_u)
    tile_v = np.where((v == tile_v) & (tile_v > 0), tile_v - 1.0, tile_v)
    return tile_u.astype(np.int64), tile_v.astype(np.int64)


class AtlasUvLayout(UvLayout):
    """Concrete :class:`~spz_tex.types.UvLayout` used by spz_tex.

    Tiles are packed row-major into a ``cols x rows`` grid, ordered by UDIM
    number, starting in the **top-left** corner of the atlas image (the first
    tile is where a human expects it when opening the PNG).  Because atlas UVs
    keep the glTF/OBJ bottom-left origin, that top row occupies the highest
    ``v`` values.

    Mapping (per UV inside tile ``t``, with local ``lu, lv`` in ``[0, 1]``)::

        atlas_u = (col + lu) / cols
        atlas_v = (rows - 1 - row + lv) / rows        # row counted from the top

    A single-tile layout (``grid == (1, 1)``) is the identity, which is why
    single-tile exports can write ``mesh.uvs`` unchanged.

    :meth:`map_uv` returns atlas UVs in **UV space** (bottom-left origin), ready
    to be written into a GLB/OBJ.  :meth:`map_uv_image` returns the same points
    in **image space** (V flipped, top-left origin) for rasterising into a PIL
    image: ``col = u * width``, ``row = v * height``.
    """

    def __init__(
        self,
        tile_origin: np.ndarray,
        tile_uv_ranges: np.ndarray,
        tile_indices: Sequence[int],
        grid: tuple[int, int],
        tile_keys: np.ndarray,
    ) -> None:
        super().__init__(
            tile_origin=np.asarray(tile_origin, dtype=np.float32),
            tile_uv_ranges=np.asarray(tile_uv_ranges, dtype=np.float32),
            tile_indices=[int(i) for i in tile_indices],
            grid=(int(grid[0]), int(grid[1])),
        )
        self.tile_keys = np.asarray(tile_keys, dtype=np.int64).reshape(-1, 2)
        self._min_tile = (
            self.tile_keys.min(axis=0) if len(self.tile_keys) else np.zeros(2, np.int64)
        )
        self._max_tile = (
            self.tile_keys.max(axis=0) if len(self.tile_keys) else np.zeros(2, np.int64)
        )
        codes = self.tile_keys[:, 1] * 4096 + self.tile_keys[:, 0]
        self._sorted_codes = codes[np.argsort(codes)]
        self._sorted_order = np.argsort(codes)

    # -- info -------------------------------------------------------------
    @property
    def cols(self) -> int:
        return self.grid[0]

    @property
    def rows(self) -> int:
        return self.grid[1]

    def tile_name(self, tile_index: int) -> int:
        """UDIM number for a layout tile index."""
        return self.tile_indices[int(tile_index)]

    # -- mapping ----------------------------------------------------------
    def _resolve(
        self, uvs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
        tile_u, tile_v = _tile_coordinates(uv)
        if (tile_u < 0).any() or (tile_v < 0).any():
            raise UvLayoutError(
                "negative UV tiles are not supported; found UVs below 0.0"
            )
        lookup_u = np.clip(tile_u, self._min_tile[0], self._max_tile[0])
        lookup_v = np.clip(tile_v, self._min_tile[1], self._max_tile[1])
        code = lookup_v * 4096 + lookup_u
        pos = np.searchsorted(self._sorted_codes, code)
        pos = np.clip(pos, 0, max(len(self._sorted_codes) - 1, 0))
        index = (
            self._sorted_order[pos]
            if len(self._sorted_codes)
            else np.zeros_like(code)
        )
        # Out-of-layout UVs (e.g. a stray island) are clamped into the nearest
        # known tile rather than raising: rendering must not fail mid-bake.
        local_u = np.clip(uv[:, 0] - tile_u, 0.0, 1.0)
        local_v = np.clip(uv[:, 1] - tile_v, 0.0, 1.0)
        return index.astype(np.int64), local_u, local_v, uv

    def map_uv(self, uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map model UVs to atlas UVs (bottom-left origin, inside ``[0, 1]``).

        Returns ``(atlas_uv, tile_index)``: ``(N, 2)`` float32 and ``(N,)``
        int32.  ``tile_index`` indexes this layout's ``tile_indices``, *not* the
        UDIM number.
        """
        index, local_u, local_v, _ = self._resolve(uvs)
        cols, rows = self.grid
        col = (index % cols).astype(np.float64)
        row = (index // cols).astype(np.float64)
        atlas_u = (col + local_u) / cols
        atlas_v = (rows - 1.0 - row + local_v) / rows
        atlas = np.stack([atlas_u, atlas_v], axis=1)
        atlas = np.clip(atlas, 0.0, 1.0).astype(np.float32)
        return atlas, index.astype(np.int32)

    def map_uv_image(self, uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map model UVs to atlas *image* coordinates (top-left, V down).

        Use this for baking into a PIL/numpy image::

            image_uv, tile = layout.map_uv_image(mesh.uvs)
            col = (image_uv[:, 0] * width).astype(int)
            row = (image_uv[:, 1] * height).astype(int)

        The returned ``v`` is ``1 - map_uv(...)[0][:, 1]`` so that the baked
        image and the exported UVs describe the same texels.
        """
        atlas, index = self.map_uv(uvs)
        image = np.stack([atlas[:, 0], 1.0 - atlas[:, 1]], axis=1)
        return np.clip(image, 0.0, 1.0).astype(np.float32), index


def build_uv_layout(mesh: MeshData) -> UvLayout:
    """Derive the atlas layout for a mesh's UVs.

    UVs are bucketed into UDIM tiles with ``tile_u = floor(u)`` and
    ``tile_v = floor(v)``; a UV lying exactly on a boundary belongs to the
    lower tile.  Tiles are packed row-major into a ``ceil(sqrt(n))`` column
    grid, ordered by UDIM number.  A model entirely inside tile 1001 returns a
    single-tile ``(1, 1)`` layout whose mapping is the identity.

    Raises
    ------
    UvLayoutError
        UVs are missing, empty, non-finite or use negative tiles.
    """
    uvs = np.asarray(mesh.uvs, dtype=np.float64)
    if uvs.ndim != 2 or uvs.shape[1] != 2 or uvs.shape[0] == 0:
        raise UvLayoutError(
            f"mesh {mesh.name!r} has no usable UVs (shape {uvs.shape})"
        )
    if not np.all(np.isfinite(uvs)):
        raise UvLayoutError(f"mesh {mesh.name!r} has non-finite UVs")

    tile_u, tile_v = _tile_coordinates(uvs)
    if (tile_u < 0).any() or (tile_v < 0).any():
        raise UvLayoutError(
            f"mesh {mesh.name!r} has UVs below 0.0 "
            f"(min u={uvs[:, 0].min():.4f}, min v={uvs[:, 1].min():.4f}); "
            "negative UV tiles are not supported"
        )

    keys = np.unique(np.stack([tile_u, tile_v], axis=1), axis=0)
    keys = keys[np.lexsort((keys[:, 0], keys[:, 1]))]  # numeric UDIM order
    count = keys.shape[0]

    if count == 1 and keys[0, 0] == 0 and keys[0, 1] == 0:
        cols = rows = 1
    else:
        cols = max(1, int(math.ceil(math.sqrt(count))))
        rows = int(math.ceil(count / cols))

    ranges = np.zeros((count, 4), dtype=np.float32)
    origins = np.zeros((count, 2), dtype=np.float32)
    indices: list[int] = []
    codes = tile_v * 4096 + tile_u
    key_codes = keys[:, 1] * 4096 + keys[:, 0]
    order = np.argsort(key_codes)
    sorted_codes = key_codes[order]
    slot = np.clip(np.searchsorted(sorted_codes, codes), 0, max(count - 1, 0))
    slot = order[slot]

    for i, (tu, tv) in enumerate(keys):
        mask = slot == i
        if not mask.any():  # pragma: no cover - defensive
            continue
        tile_uv = uvs[mask]
        ranges[i] = (
            tile_uv[:, 0].min(),
            tile_uv[:, 1].min(),
            tile_uv[:, 0].max(),
            tile_uv[:, 1].max(),
        )
        col = i % cols
        row = i // cols
        origins[i] = (col / cols, (rows - 1 - row) / rows)
        indices.append(udim_index(int(tu), int(tv)))

    return AtlasUvLayout(
        tile_origin=origins,
        tile_uv_ranges=ranges,
        tile_indices=indices,
        grid=(cols, rows),
        tile_keys=keys,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _prepare_texture(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise GeometryError(f"texture must be a PIL image, got {type(image)!r}")
    if image.mode not in ("RGB", "RGBA"):
        return image.convert("RGB")
    return image


def save_texture(image: Image.Image, out_path: str | os.PathLike[str]) -> Path:
    """Write a texture as PNG, creating parent directories.

    Non-PNG suffixes are replaced with ``.png``; palette/grayscale images are
    converted to ``RGB`` first so the PNG is directly usable by DCC tools.
    """
    path = _as_path(out_path)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_texture(image).save(path, format="PNG")
    return path


def _export_uvs(mesh: MeshData, layout: UvLayout) -> np.ndarray:
    """UVs to write into the file: model UVs, or atlas UVs for UDIM models."""
    uvs = np.asarray(mesh.uvs, dtype=np.float64).reshape(-1, 2)
    if uvs.shape[0] != mesh.vertex_count:
        raise GeometryError(
            f"mesh {mesh.name!r} has {uvs.shape[0]} UVs for "
            f"{mesh.vertex_count} vertices"
        )
    if not layout.udim:
        return uvs
    # UDIM models are flattened into a single atlas; the atlas UVs are written
    # verbatim because map_uv uses the same bottom-left convention as glTF/OBJ.
    atlas, _ = layout.map_uv(uvs)
    return atlas.astype(np.float64)


def _build_trimesh(
    mesh: MeshData, uvs: np.ndarray, texture: Image.Image
) -> trimesh.Trimesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.normals, dtype=np.float64)
    # Write an explicit dielectric PBR material.  A white base colour matters:
    # glTF multiplies ``baseColorFactor`` with the texture, so any darker
    # default would tint the exported asset.  The metallic/roughness pair is
    # equally important -- glTF's default ``metallicFactor`` is 1.0, which
    # makes a textured asset read as chrome; leather/cloth should be matte.
    material = PBRMaterial(
        baseColorTexture=_prepare_texture(texture),
        baseColorFactor=(255, 255, 255, 255),
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    visual = TextureVisuals(uv=uvs.astype(np.float64), material=material)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=normals,
        visual=visual,
        process=False,
    )


def _material_image(material: object) -> Image.Image | None:
    """Return the diffuse texture of a trimesh material, whichever API it uses.

    ``SimpleMaterial`` (OBJ) stores it as ``.image``; ``PBRMaterial`` (glTF,
    and ours for export) exposes ``.baseColorTexture`` and has no ``.image``
    attribute in trimesh 4.12.
    """
    if material is None:
        return None
    for attribute in ("image", "baseColorTexture"):
        image = getattr(material, attribute, None)
        if isinstance(image, Image.Image):
            return image
    data = getattr(material, "_data", None)
    if isinstance(data, dict):
        image = data.get("baseColorTexture")
        if isinstance(image, Image.Image):
            return image
    return None


def _first_mesh(loaded: object) -> trimesh.Trimesh | None:
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene) and loaded.geometry:
        return next(iter(loaded.geometry.values()))
    if isinstance(loaded, (list, tuple)):
        for item in loaded:
            found = _first_mesh(item)
            if found is not None:
                return found
    return None


def export_glb(
    mesh: MeshData,
    texture: Image.Image,
    layout: UvLayout,
    out_path: str | os.PathLike[str],
) -> Path:
    """Export a textured, binary glTF (``.glb``) with the texture embedded.

    The written positions/normals are ``mesh.vertices`` / ``mesh.normals`` as
    they are -- since :func:`load_mesh` normalises in place, that is the
    normalised (unit bounding sphere) model.  UVs are the model's original UVs
    for single-tile models; for UDIM models the atlas-normalised UVs are written
    because the whole tile set has been flattened into one texture.

    The material is an explicit dielectric PBR material: white base colour
    factor, the baked atlas as ``baseColorTexture``, ``metallicFactor`` 0.0 and
    ``roughnessFactor`` 0.85.  Setting those explicitly matters because the
    glTF default metallic factor is 1.0, which would render the asset as a
    mirror.

    The file is re-loaded after writing and its embedded material image is
    checked (``baseColorTexture`` on the ``PBRMaterial`` trimesh builds on
    import), so a returned path always points at a valid GLB with the texture
    embedded in the binary.
    """
    path = _as_path(out_path)
    if path.suffix.lower() != ".glb":
        path = path.with_suffix(".glb")
    path.parent.mkdir(parents=True, exist_ok=True)

    uvs = _export_uvs(mesh, layout)
    glb_mesh = _build_trimesh(mesh, uvs, texture)
    try:
        glb_mesh.export(str(path), file_type="glb")
    except Exception as exc:
        raise GeometryError(f"failed to write GLB {path}: {exc}") from exc

    try:
        reloaded = trimesh.load(str(path))
    except Exception as exc:
        raise GeometryError(f"GLB {path} does not load back: {exc}") from exc
    check = _first_mesh(reloaded)
    if check is None:
        raise GeometryError(f"GLB {path} contains no mesh")
    if check.visual is None or getattr(check.visual, "uv", None) is None:
        raise GeometryError(f"GLB {path} lost its UV coordinates")
    material = getattr(check.visual, "material", None)
    if _material_image(material) is None:
        raise GeometryError(f"GLB {path} has no embedded texture image")
    return path


def export_obj(
    mesh: MeshData,
    texture: Image.Image,
    layout: UvLayout,
    out_dir: str | os.PathLike[str],
    stem: str,
) -> Path:
    """Write ``<stem>.obj`` + ``<stem>.mtl`` + ``<stem>.png`` into ``out_dir``.

    The OBJ references the material with ``mtllib``/``usemtl`` and the MTL
    references the texture with ``map_Kd``.  Positions are the (normalised)
    ``mesh.vertices``; UVs follow the same rule as :func:`export_glb`
    (original UVs for single-tile models, atlas UVs for UDIM models).

    The OBJ is re-loaded after writing to verify that UVs and the material
    texture survived the round-trip.

    Returns
    -------
    Path of the written ``.obj`` file.
    """
    directory = _as_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    clean_stem = Path(str(stem)).stem or (mesh.name or "model")
    obj_path = directory / f"{clean_stem}.obj"
    mtl_path = directory / f"{clean_stem}.mtl"
    texture_path = save_texture(texture, directory / f"{clean_stem}.png")
    material_name = f"{clean_stem}_material"

    uvs = _export_uvs(mesh, layout)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.normals, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64) + 1  # OBJ is 1-based

    mtl_path.write_text(
        "\n".join(
            [
                f"# spz_tex material for {mesh.name}",
                f"newmtl {material_name}",
                "Ka 1.000 1.000 1.000",
                "Kd 1.000 1.000 1.000",
                "Ks 0.000 0.000 0.000",
                "Ns 10.0",
                "d 1.0",
                "illum 1",
                f"map_Kd {texture_path.name}",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )

    lines: list[str] = [
        "# spz_tex export",
        f"# vertices: {len(vertices)}  faces: {len(faces)}",
        f"mtllib {mtl_path.name}",
        f"o {clean_stem}",
        f"usemtl {material_name}",
        "s 1",
    ]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
    lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in uvs)
    lines.extend(f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals)
    lines.extend(
        f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}"
        for a, b, c in faces.tolist()
    )
    lines.append("")
    obj_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    try:
        reloaded = trimesh.load(str(obj_path))
    except Exception as exc:
        raise GeometryError(f"OBJ {obj_path} does not load back: {exc}") from exc
    check = _first_mesh(reloaded)
    if check is None:
        raise GeometryError(f"OBJ {obj_path} contains no mesh")
    if getattr(check.visual, "uv", None) is None:
        raise GeometryError(f"OBJ {obj_path} lost its UV coordinates")
    material = getattr(check.visual, "material", None)
    image = _material_image(material)
    if image is None or not texture_path.exists():
        raise GeometryError(f"OBJ {obj_path} is missing its material texture")
    return obj_path


# ---------------------------------------------------------------------------
# Per-UDIM side-car export
# ---------------------------------------------------------------------------


def _tile_pixel_rects(
    layout: UvLayout, width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """Pixel rect ``(left, top, right, bottom)`` of every atlas tile.

    The rect is derived from ``layout.tile_origin`` and the grid shape, so it
    follows whatever packing the layout performed.  Edges are rounded from the
    same denominator for neighbouring tiles, which makes the rects share exact
    borders and lets the pieces be reassembled pixel-for-pixel.
    """
    columns, rows = layout.grid
    if columns <= 0 or rows <= 0:
        raise GeometryError(f"invalid atlas grid {layout.grid!r}")
    width = int(width)
    height = int(height)
    cell_w = width / columns
    cell_h = height / rows

    rects: list[tuple[int, int, int, int]] = []
    for index in range(layout.tile_count):
        origin_u, origin_v = (
            float(value) for value in np.asarray(layout.tile_origin)[index]
        )
        left = round(origin_u * width)
        right = round((origin_u + 1.0 / columns) * width)
        top = round((1.0 - origin_v - 1.0 / rows) * height)
        bottom = round((1.0 - origin_v) * height)
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise GeometryError(
                f"tile {index} does not fit the {width}x{height} atlas "
                f"(rect {left, top, right, bottom})"
            )
        if abs((right - left) - cell_w) > 1.0 or abs((bottom - top) - cell_h) > 1.0:
            raise GeometryError(
                f"tile {index} size does not match the {columns}x{rows} grid"
            )
        rects.append((left, top, right, bottom))
    return rects


def _tile_manifest(
    mesh: MeshData,
    layout: UvLayout,
    stem: str,
    atlas: Image.Image | None,
) -> dict:
    """Build the JSON document shared by the tile export and manifest writer."""
    width, height = (
        atlas.size if isinstance(atlas, Image.Image) else (None, None)
    )
    rects = (
        _tile_pixel_rects(layout, int(width), int(height))
        if width is not None and height is not None
        else [None] * layout.tile_count
    )
    ranges = np.asarray(layout.tile_uv_ranges, dtype=np.float64)
    origins = np.asarray(layout.tile_origin, dtype=np.float64)

    tiles: list[dict] = []
    for index, udim in enumerate(layout.tile_indices):
        rect = rects[index]
        tile_range = ranges[index] if index < ranges.shape[0] else None
        origin = origins[index] if index < origins.shape[0] else None
        tiles.append(
            {
                "index": index,
                "udim": int(udim),
                "file": f"{stem}.{int(udim)}.png",
                "resolution": (
                    [rect[2] - rect[0], rect[3] - rect[1]]
                    if rect is not None
                    else None
                ),
                "uv_range": (
                    [float(value) for value in tile_range]
                    if tile_range is not None
                    else None
                ),
                "atlas_uv_origin": (
                    [float(value) for value in origin]
                    if origin is not None
                    else None
                ),
                "atlas_pixel_rect": list(rect) if rect is not None else None,
            }
        )

    return {
        "mesh": mesh.name,
        "stem": stem,
        "udim": bool(layout.udim),
        "grid": [int(layout.grid[0]), int(layout.grid[1])],
        "atlas": (
            {"width": int(width), "height": int(height)}
            if width is not None and height is not None
            else None
        ),
        "tile_count": layout.tile_count,
        "tiles": tiles,
    }


def export_udim_files(
    mesh: MeshData,
    atlas: Image.Image,
    layout: UvLayout,
    out_dir: str | os.PathLike[str],
    stem: str,
) -> list[Path]:
    """Split a packed atlas back into one PNG per UDIM tile.

    Writes ``<stem>.<udim>.png`` (``<stem>.1001.png``, ``<stem>.1002.png``, ...)
    and a ``<stem>.json`` manifest into ``out_dir``.  A single-tile mesh simply
    produces ``<stem>.1001.png`` -- the whole atlas -- plus the manifest, rather
    than raising.

    Each tile is an exact crop of the packed atlas, so pasting the files back
    into the grid documented by the manifest reproduces the atlas byte-for-byte
    (PNG is lossless).  Returns the written image paths in tile order.
    """
    if not isinstance(atlas, Image.Image):
        raise GeometryError(f"atlas must be a PIL image, got {type(atlas)!r}")

    directory = _as_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    clean_stem = Path(str(stem)).stem or (mesh.name or "model")
    image = atlas.convert("RGB")
    rects = _tile_pixel_rects(layout, image.width, image.height)

    paths: list[Path] = []
    for index, udim in enumerate(layout.tile_indices):
        path = directory / f"{clean_stem}.{int(udim)}.png"
        image.crop(rects[index]).save(path, format="PNG")
        paths.append(path)

    export_texture_manifest(
        mesh,
        layout,
        directory / f"{clean_stem}.json",
        atlas=atlas,
    )
    return paths


def export_texture_manifest(
    mesh: MeshData,
    layout: UvLayout,
    out_path: str | os.PathLike[str],
    *,
    atlas: Image.Image | None = None,
) -> Path:
    """Write a JSON description of the atlas tiles and their side-car files.

    The document lists the tiles in layout order (which is row-major, ordered by
    UDIM number) with their UDIM name, file name, per-tile pixel resolution,
    the original model-space ``uv_range`` ``(u_min, v_min, u_max, v_max)``, the
    atlas-normalised origin and the atlas pixel rect.  Pass ``atlas`` when it is
    available so resolution and rects can be filled in; without it those fields
    are ``null`` and the rest of the description is still written.

    Returns the path of the written ``.json`` file.
    """
    path = _as_path(out_path)
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = _tile_manifest(mesh, layout, path.stem, atlas)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


# ---------------------------------------------------------------------------
# Derived PBR maps
# ---------------------------------------------------------------------------


def _box_mean(values: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a ``(2*radius+1)^2`` window with edge padding."""
    if radius <= 0:
        return values.copy()
    height, width = values.shape
    window = 2 * radius + 1

    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    column_sum = np.cumsum(padded, axis=0)
    column_sum = np.vstack(
        [np.zeros((1, width), dtype=values.dtype), column_sum]
    )
    rows = column_sum[window : window + height] - column_sum[:height]
    rows /= window

    padded = np.pad(rows, ((0, 0), (radius, radius)), mode="edge")
    row_sum = np.cumsum(padded, axis=1)
    row_sum = np.hstack([np.zeros((height, 1), dtype=values.dtype), row_sum])
    out = row_sum[:, window : window + width] - row_sum[:, :width]
    out /= window
    return out


def derive_pbr_maps(
    atlas: Image.Image,
    *,
    roughness: float | str | None = 0.35,
    metallic: float | str = "auto",
) -> dict[str, Image.Image]:
    """Derive cheap 8-bit PBR maps from an atlas using heuristics.

    These are **heuristics, not a de-lighting solve**.  They exist so an export
    can carry plausible roughness/height/metallic side-cars without another
    model pass; a real material author should override them.

    ``roughness``
        Local luminance variance drives the value: smooth areas (low variance)
        are smoother, busy areas are rougher.  ``roughness`` is the *base* value
        for smooth areas in ``[0, 0.95]`` (default ``0.35``, or ``"auto"`` for
        the same); the busy end always reaches ``0.95``.  Result is greyscale
        ``L`` in ``0.35 .. 0.95`` (8-bit ``90 .. 242``).

    ``height``
        Plain luminance, used as a cheap bump source (bright = high).

    ``metallic``
        HSV saturation times a luma/"specular" proxy, restricted to strongly
        saturated and bright pixels.  The mask is clamped hard: by default it
        covers at most 5 % of the atlas and pixels are either ``0`` or ``255``.
        Pass ``"none"`` for a flat zero map.  A float is an area cap in
        ``[0, 0.05]`` (``0`` behaves like ``"none"``); values above 0.05 are
        clamped to 0.05.

    Returns
    -------
    dict
        ``{"roughness": L, "height": L, "metallic": L}``, each the same pixel
        size as ``atlas``.
    """
    rgb = np.asarray(atlas.convert("RGB"), dtype=np.float64) / 255.0
    luma = (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    )

    # -- roughness: local standard deviation -> 0.35 .. 0.95 -----------------
    radius = max(1, min(atlas.width, atlas.height) // 64)
    radius = min(radius, 16)
    mean = _box_mean(luma, radius)
    mean_sq = _box_mean(luma * luma, radius)
    variance = np.clip(mean_sq - mean * mean, 0.0, None)
    deviation = np.sqrt(variance)
    # 0.18 is roughly the contrast of a busy texture in 0..1 luma.
    busy = np.clip(deviation / 0.18, 0.0, 1.0)

    if roughness is None:
        base = 0.35
    elif isinstance(roughness, str):
        if roughness.strip().lower() not in {"auto", "default"}:
            raise ValueError(
                f"roughness must be a number or 'auto', got {roughness!r}"
            )
        base = 0.35
    else:
        base = float(roughness)
    base = float(np.clip(base, 0.0, 0.95))
    rough = base + (0.95 - base) * busy
    # 0.35..0.95 in 8-bit; the explicit pixel clamp keeps the endpoints inside
    # the documented range despite round-half-even.
    rough_pixels = np.clip(np.rint(np.clip(rough, 0.35, 0.95) * 255.0), 90, 242)

    # -- height: luminance ---------------------------------------------------
    height_map = luma

    # -- metallic: saturated bright regions, top-k area cap ------------------
    maximum = rgb.max(axis=-1)
    minimum = rgb.min(axis=-1)
    saturation = np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 1e-9,
    )
    bright = np.clip((luma - 0.55) / 0.45, 0.0, 1.0)
    saturated = np.clip((saturation - 0.45) / 0.55, 0.0, 1.0)
    score = saturated * bright
    strong = (saturation >= 0.45) & (luma >= 0.55)
    score = np.where(strong, score, 0.0)

    if isinstance(metallic, str):
        mode = metallic.strip().lower()
        if mode == "none":
            cap = 0.0
        elif mode in {"auto", "default"}:
            cap = 0.05
        else:
            raise ValueError(
                f"metallic must be 'auto', 'none' or a number, got {metallic!r}"
            )
    elif metallic is None:
        cap = 0.05
    else:
        cap = float(np.clip(float(metallic), 0.0, 0.05))

    metallic_map = np.zeros_like(luma)
    flat = score.ravel()
    # Strictly below the cap: with a size divisible by 20, ``floor(5 %)`` would
    # cover exactly 5.0 % and a "never more than" assertion would be borderline.
    budget = max(0, int(np.ceil(cap * flat.size)) - 1)
    if budget > 0:
        chosen = np.argpartition(flat, flat.size - budget)[flat.size - budget :]
        mask = np.zeros(flat.size, dtype=bool)
        mask[chosen] = True
        mask = mask.reshape(score.shape) & (score > 0.0)
        metallic_map[mask] = 1.0

    return {
        "roughness": Image.fromarray(rough_pixels.astype(np.uint8), "L"),
        "height": _as_grey(height_map),
        "metallic": _as_grey(metallic_map),
    }


def _as_grey(values: np.ndarray) -> Image.Image:
    """Encode a ``0..1`` float array as a PIL ``L`` image."""
    return Image.fromarray(
        np.clip(np.rint(np.asarray(values) * 255.0), 0, 255).astype(np.uint8),
        "L",
    )


def export_pbr_maps(
    maps: dict[str, Image.Image],
    out_dir: str | os.PathLike[str],
    stem: str,
) -> list[Path]:
    """Write derived PBR maps as ``<stem>_<name>.png`` greyscale PNGs.

    ``maps`` is normally the output of :func:`derive_pbr_maps`; any keys it
    contains are written, with the three canonical maps first for stable output
    ordering.  Images are forced to 8-bit ``L`` so a downstream material setup
    reads the values as data, not colour.
    """
    directory = _as_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    clean_stem = Path(str(stem)).stem or "model"
    ordered = [name for name in ("roughness", "height", "metallic") if name in maps]
    ordered.extend(name for name in maps if name not in ordered)

    paths: list[Path] = []
    for name in ordered:
        image = maps[name]
        if not isinstance(image, Image.Image):
            raise GeometryError(
                f"PBR map {name!r} must be a PIL image, got {type(image)!r}"
            )
        path = directory / f"{clean_stem}_{name}.png"
        image.convert("L").save(path, format="PNG")
        paths.append(path)
    return paths
