"""Ingestion front door: accept any mesh *or* gaussian-splat / point cloud.

The rest of ``spz_tex`` bakes into a UV atlas and therefore needs a triangle
mesh with per-vertex UVs.  This module turns everything else into that shape:

* a **mesh** with UVs is handed straight to :func:`spz_tex.geometry.load_mesh`;
* a **mesh without UVs** is unwrapped (:func:`unwrap_mesh`);
* a **point cloud** or **3D-Gaussian splat** is reconstructed into a mesh with
  Open3D's Poisson surface reconstruction, then unwrapped.

Unwrap strategy: xatlas first, box projection as the bounded fallback
--------------------------------------------------------------------
``xatlas`` is the right unwrapper for authored meshes, but marching-cubes
surfaces (Poisson output) are covered in staircase normals that make it cut
thousands of tiny charts: the 150k-face bag reconstruction produced 7,559
islands, median 3 faces, so the baked atlas was a per-chart patchwork.

:func:`unwrap_mesh` therefore **bounds** the chart count.  With
``strategy="auto"`` it tries xatlas, counts the charts with
:func:`count_uv_charts` and keeps the result only when it stays under
``max_charts`` (default ``max(50, faces // 200)``).  Otherwise -- and whenever
``strategy="box"`` is forced -- it falls back to :func:`box_project_uv`: a
per-face dominant-axis projection packed into a 3x2 atlas grid.  That gives
six atlas cells in ~0.1 s on the bag instead of ~9,000 charts in ~55 s.

Nothing here changes the render/bake/export pipeline: it only produces the
:class:`~spz_tex.types.MeshData` those stages already consume.

Reconstructions are re-oriented outward
--------------------------------------
Poisson inherits the *sign* of the estimated point normals, and
``orient_normals_consistent_tangent_plane`` only makes them consistent, not
outward: the 150k-point bag came back inside-out (negative signed volume).
Such a shell still renders and unwraps, but the baker weights every sample by
``dot(normal, to_camera) ** facing_power``, so an inside-out surface loses
about three quarters of its visible texels to the facing test and bakes as
stripes/confetti.  :func:`_orient_outward` flips inside-out shells before they
reach the unwrapper.

Heavy dependencies are optional and imported lazily
-----------------------------------------------
``open3d`` (point-cloud reconstruction) and ``xatlas`` (unwrapping) are only
imported when their path is actually taken, so a plain UV-mapped mesh run
never pays for them.  ``plyfile`` is only imported to read a PLY's vertex
payload (never to classify it).

Input formats
-------------
``.ply`` / ``.splat``
    ``sniff`` walks the PLY header (a few hundred bytes) instead of loading
    the vertex payload, so classifying a 1 GB scan file is cheap.  A PLY whose
    vertex element carries gaussian properties (``f_dc_*``, ``opacity``,
    ``scale_*``, ``rot_*``) is a **splat**; one with faces is a **mesh**; one
    with only vertices is a **points** cloud.

``.splat``
    This is *not* a PLY file.  It is the raw 32-byte-record format popularised
    by the WebGL 3DGS viewers: ``x, y, z`` (float32), ``scale[3]`` (float32),
    ``rgba`` (uint8[4]), ``rot[4]`` (uint8[4]).  This module parses that common
    layout.  A file whose size is not a multiple of 32 is rejected with an
    :class:`IngestError` naming the expected layout.

Everything is deterministic: subsampling uses a fixed seed and Open3D runs
Poisson single-threaded, so repeated runs yield identical topology and UVs.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import geometry
from .geometry import MissingUvError
from .types import MeshData

if TYPE_CHECKING:  # pragma: no cover - typing only
    import trimesh

__all__ = [
    "IngestError",
    "IngestReport",
    "box_project_uv",
    "count_uv_charts",
    "format_count",
    "load_any",
    "points_to_mesh",
    "sniff",
    "unwrap_mesh",
]

logger = logging.getLogger(__name__)

#: Properties that identify a 3D-Gaussian-splat PLY.  ``opacity`` alone is a
#: common point-cloud attribute, so at least one of the structural markers must
#: be present before a PLY is treated as a splat.
_SPLAT_MARKERS = frozenset(
    {"f_dc_0", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
)

#: Byte size of one record in the `.splat` (antimatter15-style) format.
_SPLAT_RECORD_BYTES = 32
_SPLAT_RECORD = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("scale_0", "<f4"),
        ("scale_1", "<f4"),
        ("scale_2", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("alpha", "u1"),
        ("rot_0", "u1"),
        ("rot_1", "u1"),
        ("rot_2", "u1"),
        ("rot_3", "u1"),
    ]
)

#: A Poisson reconstruction needs a couple of hundred samples to be meaningful.
_MIN_POINTS = 200
#: Header segment we are willing to read while classifying a PLY.
_MAX_PLY_HEADER_BYTES = 1 << 20
#: Robust outlier cut: more than this many standard deviations from the median.
_OUTLIER_SIGMA = 6.0
#: Default deterministic subsample seed (never use an unseeded RNG).
_SUBSAMPLE_SEED = 0
#: Vertices are cropped to the input bounds inflated by this fraction.
_CROP_PAD = 0.02

#: UV charts are counted on ``(position, uv)`` keys rounded to this many
#: decimals; it must match the precision the baking stage can distinguish.
_UV_WELD_DECIMALS = 6

#: Accepted ``--unwrap-strategy`` values.
_UNWRAP_STRATEGIES = ("auto", "xatlas", "box")

#: Default box-projection margin between the atlas border and each cell.
BOX_MARGIN = 0.01

#: Box-projection cell grid.  Six dominant axes -> 3 columns x 2 rows.
_BOX_COLUMNS = 3
_BOX_ROWS = 2

#: Poisson leaves tiny floating shells around the surface (the bag
#: reconstruction had 137 of them, <=52 faces each, 0.5% of the mesh).  A
#: component smaller than this fraction of the triangle count is debris: it is
#: never part of the subject and each one would become a separate UV chart.
_MIN_COMPONENT_FRACTION = 0.001
#: Safety stop for the vectorised union-find pointer jumping (log2 rounds are
#: enough; the cap only guards against a pathological input).
_MAX_UNION_ROUNDS = 64


class IngestError(RuntimeError):
    """Raised when an input file cannot be classified or turned into a mesh.

    The CLI maps this to exit code 2 (bad input), like
    :class:`~spz_tex.geometry.GeometryError`.
    """


@dataclass
class IngestReport:
    """What :func:`load_any` had to do to accept the input.

    ``kind`` is ``"mesh"``, ``"points"`` or ``"splat"``; ``source_points`` is
    the vertex/point count of the input before reconstruction; ``mesh_faces``
    is the triangle count of the mesh handed to the pipeline;
    ``unwrap_seconds`` covers the whole unwrap call (xatlas trial, chart count
    and box projection if it ran), not reconstruction.  ``unwrap_strategy`` is
    the strategy that *won* (``"xatlas"`` or ``"box"``) and ``charts`` is the
    :func:`count_uv_charts` result for the mesh that was kept, so a caller can
    report both without re-deriving them.  ``note`` is a human-readable
    one-line description (safe to print).
    """

    kind: str = ""
    source_points: int = 0
    mesh_faces: int = 0
    unwrapped: bool = False
    unwrap_seconds: float = 0.0
    unwrap_strategy: str = ""
    charts: int = 0
    note: str = ""


# ---------------------------------------------------------------------------
# Cheap classification
# ---------------------------------------------------------------------------


@dataclass
class _PlyElement:
    count: int
    properties: list[str]


@dataclass
class _PlyHeader:
    fmt: str
    elements: dict[str, _PlyElement]


def _read_ply_header(path: Path) -> _PlyHeader:
    """Read only the ASCII PLY header, never the vertex payload."""
    try:
        handle = path.open("rb")
    except OSError as exc:  # pragma: no cover - permission / handle
        raise IngestError(f"cannot read {path}: {exc}") from exc
    with handle:
        magic = handle.readline().strip()
        if magic != b"ply":
            raise IngestError(f"{path.name}: not a PLY file (missing 'ply' magic)")
        fmt = ""
        elements: dict[str, _PlyElement] = {}
        current: str | None = None
        consumed = 0
        while True:
            line = handle.readline()
            if not line:
                raise IngestError(f"{path.name}: truncated PLY header")
            consumed += len(line)
            if consumed > _MAX_PLY_HEADER_BYTES:
                raise IngestError(
                    f"{path.name}: PLY header is implausibly large "
                    f"({consumed} bytes without 'end_header')"
                )
            text = line.decode("latin-1").strip()
            if text == "end_header":
                break
            if not text or text.startswith(("comment", "obj_info")):
                continue
            parts = text.split()
            keyword = parts[0]
            if keyword == "format" and len(parts) >= 2:
                fmt = parts[1]
            elif keyword == "element" and len(parts) >= 3:
                try:
                    count = int(parts[2])
                except ValueError as exc:
                    raise IngestError(
                        f"{path.name}: invalid PLY element line {text!r}"
                    ) from exc
                current = parts[1]
                elements[current] = _PlyElement(count=count, properties=[])
            elif keyword == "property" and current is not None:
                # ``property list uchar int vertex_indices`` -> name is last.
                elements[current].properties.append(parts[-1])
        if not fmt:
            raise IngestError(f"{path.name}: PLY header has no 'format' line")
        return _PlyHeader(fmt=fmt, elements=elements)


def _sniff_ply(path: Path) -> str:
    header = _read_ply_header(path)
    vertex = header.elements.get("vertex")
    if vertex is None or vertex.count <= 0:
        raise IngestError(f"{path.name}: PLY has no vertices")
    face = header.elements.get("face")
    if face is not None and face.count > 0:
        return "mesh"
    properties = set(vertex.properties)
    if properties & _SPLAT_MARKERS:
        return "splat"
    return "points"


def _sniff_obj(path: Path) -> str:
    """Scan a text OBJ for vertices/faces without loading it into trimesh."""
    has_vertex = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("v "):
                    has_vertex = True
                elif line.startswith("f "):
                    return "mesh"
    except OSError as exc:  # pragma: no cover - permission / handle
        raise IngestError(f"cannot read {path}: {exc}") from exc
    if has_vertex:
        return "points"
    raise IngestError(f"{path.name}: OBJ contains neither vertices nor faces")


def _sniff_with_trimesh(path: Path) -> str:
    """Fallback for binary/other formats: let trimesh resolve the topology."""
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - trimesh is a hard dep
        raise IngestError("trimesh is required to read this file") from exc
    try:
        loaded = trimesh.load(str(path), force="scene", process=False)
    except Exception as exc:  # trimesh raises many unrelated exceptions
        raise IngestError(f"{path.name}: could not be read ({exc})") from exc
    faces = 0
    vertices = 0

    def visit(item: object) -> None:
        nonlocal faces, vertices
        if isinstance(item, trimesh.Trimesh):
            vertices += len(item.vertices)
            faces += len(item.faces)
        elif isinstance(item, trimesh.PointCloud):
            vertices += len(item.vertices)
        elif isinstance(item, trimesh.Scene):
            for value in item.geometry.values():
                visit(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                visit(value)

    visit(loaded)
    if faces > 0:
        return "mesh"
    if vertices > 0:
        return "points"
    raise IngestError(f"{path.name}: file contains no geometry")


def sniff(path: str | os.PathLike[str]) -> str:
    """Classify ``path`` as ``"mesh"``, ``"points"`` or ``"splat"``.

    Only a PLY header (not its payload) is read for ``.ply`` files, so this is
    cheap even for multi-gigabyte scans.  ``.splat`` files are recognised by
    their 32-byte record layout.  Anything else is probed structurally, and
    junk raises :class:`IngestError` (never a bare ``trimesh`` error).
    """
    src = path if isinstance(path, Path) else Path(path)
    if not src.exists():
        raise IngestError(f"input file not found: {src}")
    if not src.is_file():
        raise IngestError(f"input is not a file: {src}")
    suffix = src.suffix.lower()

    if suffix == ".ply":
        return _sniff_ply(src)
    if suffix == ".splat":
        try:
            size = src.stat().st_size
        except OSError as exc:  # pragma: no cover
            raise IngestError(f"cannot stat {src}: {exc}") from exc
        if size <= 0:
            raise IngestError(f"{src.name}: empty .splat file")
        if size % _SPLAT_RECORD_BYTES:
            raise IngestError(
                f"{src.name}: not a valid .splat file (size {size} is not a "
                f"multiple of {_SPLAT_RECORD_BYTES}-byte records)"
            )
        return "splat"
    if suffix == ".obj":
        return _sniff_obj(src)
    if suffix in {".xyz", ".pts"}:
        return "points"

    return _sniff_with_trimesh(src)


# ---------------------------------------------------------------------------
# Point / splat readers
# ---------------------------------------------------------------------------


def _require_plyfile():
    try:
        import plyfile
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise IngestError(
            "reading PLY point/splat payloads needs 'plyfile'; install it with "
            "'pip install plyfile'"
        ) from exc
    return plyfile


def _structured_columns(element: object, names: tuple[str, ...]) -> np.ndarray:
    missing = [name for name in names if name not in element.data.dtype.names]
    if missing:
        raise IngestError(
            f"PLY vertex element is missing {', '.join(missing)}"
        )
    return np.column_stack([np.asarray(element[name]) for name in names])


def _read_ply_vertices(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read xyz (and optional normals) from a PLY, ignoring other properties."""
    plyfile = _require_plyfile()
    try:
        data = plyfile.PlyData.read(str(path))
    except Exception as exc:
        raise IngestError(f"{path.name}: invalid PLY payload ({exc})") from exc
    if "vertex" not in data:
        raise IngestError(f"{path.name}: PLY has no vertex element")
    vertex = data["vertex"]
    points = _structured_columns(vertex, ("x", "y", "z")).astype(np.float64)
    names = vertex.data.dtype.names or ()
    normals = None
    if all(axis in names for axis in ("nx", "ny", "nz")):
        candidate = _structured_columns(vertex, ("nx", "ny", "nz")).astype(np.float64)
        if np.all(np.isfinite(candidate)) and np.any(
            np.linalg.norm(candidate, axis=1) > 1e-9
        ):
            normals = candidate
    return points, normals


def _read_splat_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read xyz + opacity from a 3DGS PLY (extra properties are ignored)."""
    plyfile = _require_plyfile()
    try:
        data = plyfile.PlyData.read(str(path))
    except Exception as exc:
        raise IngestError(f"{path.name}: invalid splat PLY ({exc})") from exc
    if "vertex" not in data:
        raise IngestError(f"{path.name}: splat PLY has no vertex element")
    vertex = data["vertex"]
    points = _structured_columns(vertex, ("x", "y", "z")).astype(np.float64)
    names = vertex.data.dtype.names or ()
    opacity = None
    if "opacity" in names:
        raw = np.asarray(vertex["opacity"], dtype=np.float64)
        if np.all(np.isfinite(raw)):
            # 3DGS stores opacity as a sigmoid logit; if the file already holds
            # probabilities (0..1) leave them alone.
            if raw.size and (raw.min() < 0.0 or raw.max() > 1.0):
                raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))
            opacity = raw
    return points, opacity


def _read_splat_binary(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        records = np.fromfile(str(path), dtype=_SPLAT_RECORD)
    except OSError as exc:  # pragma: no cover
        raise IngestError(f"cannot read {path}: {exc}") from exc
    points = np.column_stack(
        [records["x"], records["y"], records["z"]]
    ).astype(np.float64)
    opacity = records["alpha"].astype(np.float64) / 255.0
    return points, opacity


def _read_xyz_text(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        points = np.loadtxt(str(path), ndmin=2, dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise IngestError(f"{path.name}: cannot parse point list ({exc})") from exc
    if points.ndim != 2 or points.shape[1] < 3:
        raise IngestError(f"{path.name}: expected at least 3 columns of coordinates")
    return points[:, :3], None


def _read_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a non-splat point cloud (PLY/XYZ, or anything trimesh understands)."""
    suffix = path.suffix.lower()
    if suffix == ".ply":
        return _read_ply_vertices(path)
    if suffix in {".xyz", ".pts"}:
        return _read_xyz_text(path)

    import trimesh

    try:
        loaded = trimesh.load(str(path), force="scene", process=False)
    except Exception as exc:
        raise IngestError(f"{path.name}: could not be read ({exc})") from exc
    if isinstance(loaded, trimesh.PointCloud):
        return np.asarray(loaded.vertices, dtype=np.float64), None
    if isinstance(loaded, trimesh.Scene):
        chunks = [
            np.asarray(item.vertices, dtype=np.float64)
            for item in loaded.geometry.values()
            if isinstance(item, trimesh.Trimesh) and len(item.vertices)
        ]
        if chunks:
            return np.concatenate(chunks, axis=0), None
    if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) == 0:
        return np.asarray(loaded.vertices, dtype=np.float64), None
    raise IngestError(f"{path.name}: no point cloud could be read from this file")


# ---------------------------------------------------------------------------
# Cleaning / subsampling
# ---------------------------------------------------------------------------


def _clean_points(
    points: np.ndarray,
    opacity: np.ndarray | None,
    *,
    max_points: int,
    opacity_min: float | None,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if opacity is not None:
        opacity = np.asarray(opacity, dtype=np.float64).reshape(-1)
        if opacity.shape[0] != points.shape[0]:
            opacity = None
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        if normals.shape[0] != points.shape[0]:
            normals = None

    finite = np.all(np.isfinite(points), axis=1)
    if opacity is not None:
        finite &= np.isfinite(opacity)
    dropped_nonfinite = int((~finite).sum())
    points = points[finite]
    if opacity is not None:
        opacity = opacity[finite]
    if normals is not None:
        normals = normals[finite]

    if opacity_min is not None and opacity is not None and points.shape[0]:
        keep = opacity >= float(opacity_min)
        dropped_opacity = int((~keep).sum())
        points = points[keep]
        opacity = opacity[keep]
        if normals is not None:
            normals = normals[keep]
    else:
        dropped_opacity = 0

    if points.shape[0] == 0:
        raise IngestError(
            "no usable points left after removing non-finite values"
            + (
                f" and points below opacity {opacity_min}"
                if opacity_min is not None and opacity is not None
                else ""
            )
        )

    # Robust outlier rejection per axis: more than 6 sigma from the median.
    median = np.median(points, axis=0)
    spread = points.std(axis=0)
    keep = np.ones(points.shape[0], dtype=bool)
    for axis in range(3):
        if spread[axis] > 1e-12:
            keep &= np.abs(points[:, axis] - median[axis]) <= _OUTLIER_SIGMA * spread[axis]
    dropped_outliers = int((~keep).sum())
    points = points[keep]
    if opacity is not None:
        opacity = opacity[keep]
    if normals is not None:
        normals = normals[keep]

    if points.shape[0] == 0:
        raise IngestError("every input point was rejected as an outlier")

    dropped_subsample = 0
    if max_points > 0 and points.shape[0] > int(max_points):
        dropped_subsample = points.shape[0] - int(max_points)
        rng = np.random.default_rng(_SUBSAMPLE_SEED)
        index = rng.choice(points.shape[0], size=int(max_points), replace=False)
        index.sort()
        points = points[index]
        if opacity is not None:
            opacity = opacity[index]
        if normals is not None:
            normals = normals[index]

    logger.info(
        "points: %d kept (dropped %d non-finite, %d by opacity, %d outliers, "
        "%d subsampled)",
        points.shape[0],
        dropped_nonfinite,
        dropped_opacity,
        dropped_outliers,
        dropped_subsample,
    )
    return points, opacity, normals


# ---------------------------------------------------------------------------
# Mesh reconstruction
# ---------------------------------------------------------------------------


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise IngestError(
            "point-cloud/splat reconstruction needs 'open3d'; install it with "
            "'pip install open3d' (plain UV-mapped meshes do not need it)"
        ) from exc
    try:
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    except Exception as exc:  # noqa: BLE001 - pragma: no cover - older builds
        logger.debug("could not lower open3d verbosity: %s", exc)
    return o3d


def _fill_small_holes(
    mesh: trimesh.Trimesh, *, max_loop_edges: int = 256
) -> trimesh.Trimesh:
    """Fan-fill boundary loops left behind by density trimming.

    Removing low-density vertices cuts small holes in an otherwise closed
    Poisson surface.  ``trimesh.repair.fill_holes`` refuses arbitrary loops, so
    we close each small boundary loop around its centroid, preserving the
    surface's winding.  Large loops (a real crop through the shell) are left
    open: the result stays "watertight-ish" rather than inventing geometry.
    """
    import trimesh

    counts = np.bincount(mesh.edges_unique_inverse)
    boundary = mesh.edges_unique[counts == 1]
    if boundary.shape[0] == 0:
        return mesh

    boundary_set = {tuple(int(value) for value in edge) for edge in boundary}
    directed: dict[int, int] = {}
    for face in np.asarray(mesh.faces):
        for index in range(3):
            a = int(face[index])
            b = int(face[(index + 1) % 3])
            if (min(a, b), max(a, b)) in boundary_set:
                directed.setdefault(a, b)

    loops: list[list[int]] = []
    visited: set[int] = set()
    for start in sorted(directed):
        if start in visited:
            continue
        loop: list[int] = []
        current = start
        while current not in visited and current in directed:
            visited.add(current)
            loop.append(current)
            current = directed[current]
        if current == start and len(loop) >= 3:
            loops.append(loop)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = [np.asarray(mesh.faces)]
    extra: list[np.ndarray] = []
    for loop in loops:
        if len(loop) > max_loop_edges:
            continue
        centroid = vertices[loop].mean(axis=0)
        index = vertices.shape[0] + len(extra)
        extra.append(centroid)
        for corner in range(len(loop)):
            # Reverse the boundary direction: the surface's directed edge
            # ``a -> b`` needs the patch to traverse ``b -> a``.
            faces.append(
                np.array(
                    [[loop[(corner + 1) % len(loop)], loop[corner], index]],
                    dtype=np.int64,
                )
            )
    if not extra:
        return mesh
    filled = trimesh.Trimesh(
        vertices=np.vstack([vertices, np.asarray(extra)]),
        faces=np.vstack(faces),
        process=False,
    )
    logger.info(
        "close: filled %d boundary loop(s), %d faces -> %d faces",
        len(extra),
        int(mesh.faces.shape[0]),
        int(filled.faces.shape[0]),
    )
    return filled


def _drop_small_components(mesh, *, min_faces: int):
    """Remove floating Poisson debris: components below ``min_faces``.

    Poisson extrapolates a few tiny closed shells around the scan (the bag had
    137 shells of <= 52 faces).  They are not part of the subject, they are
    invisible in a render, and each one would become its own UV chart.  Only
    components far below :data:`_MIN_COMPONENT_FRACTION` are dropped.
    """
    try:
        clusters, counts, _areas = mesh.cluster_connected_triangles()
    except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive
        logger.debug("could not cluster connected triangles: %s", exc)
        return mesh
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    if counts.size <= 1:
        return mesh
    keep = counts[np.asarray(clusters, dtype=np.int64)] >= int(min_faces)
    if bool(keep.all()):
        return mesh
    dropped_components = int(np.count_nonzero(counts < int(min_faces)))
    dropped_faces = int(np.count_nonzero(~keep))
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    logger.info(
        "cleanup: dropped %d floating debris faces in %d component(s) "
        "below %d faces",
        dropped_faces,
        dropped_components,
        int(min_faces),
    )
    return mesh


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume of a (closed-ish) triangle shell, divergence theorem."""
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def _orient_outward(mesh, *, min_faces: int = 8):
    """Flip reconstructed shells whose winding/normals point into the surface.

    Poisson takes the surface orientation from the estimated point normals, and
    ``orient_normals_consistent_tangent_plane`` only makes those *consistent*,
    not outward.  The 150k-point bag therefore came back with a negative signed
    volume and ``dot(face_normal, outward)`` averaging -0.35: ~74% of its faces
    were inside-out.

    Nothing downstream culls back faces, so such a mesh still renders and
    unwraps -- but :class:`~spz_tex.project.UvBaker` weights every sample by
    ``dot(normal, to_camera) ** facing_power``.  An inside-out surface fails
    that facing test for most of its *visible* texels, so only the few creases
    whose normals happen to point at the camera get painted: the atlas comes
    out striped/confetti and coverage collapses to ~30%.  This restores an
    outward orientation before the mesh reaches the unwrapper.

    The decision is the divergence-theorem volume of each connected shell,
    which is orientation-exact for a closed surface and a stable approximation
    for the small open patches Poisson leaves behind.

    Deterministic and cheap: one passthrough over the connected components.
    """
    import trimesh

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    if faces.size == 0:
        return mesh
    try:
        components = trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(faces.shape[0]), min_len=1
        )
    except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive
        logger.debug("could not split components for orientation: %s", exc)
        components = [np.arange(faces.shape[0])]

    flipped_faces = 0
    flipped_shells = 0
    for component in components:
        if component.size < int(min_faces):
            continue
        if _signed_volume(vertices, faces[component]) < 0.0:
            faces[component] = faces[component][:, ::-1]
            flipped_faces += int(component.size)
            flipped_shells += 1
    if flipped_faces:
        logger.info(
            "orientation: flipped %d inside-out shell(s), %d faces",
            flipped_shells,
            flipped_faces,
        )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def points_to_mesh(
    points: np.ndarray,
    *,
    depth: int = 9,
    density_quantile: float = 0.01,
    normals: np.ndarray | None = None,
    max_faces: int = 250_000,
) -> trimesh.Trimesh:
    """Reconstruct a mesh from a point cloud with Open3D Poisson.

    Pipeline: estimate normals with a kNN search (unless ``normals`` are
    supplied), Poisson-reconstruct at ``depth``, drop vertices below
    ``density_quantile`` (they are the extrapolated "fluff" around the
    surface), crop to the input bounds inflated by 2% and remove degenerate
    triangles.  The result is a closed, watertight-ish surface.

    Poison at ``depth=9`` can emit several hundred thousand triangles for a
    150k-point cloud.  ``max_faces`` caps that with a quadric simplification
    *before* unwrapping; pass ``0`` to keep the full resolution.  The default
    is 250k: box projection unwraps 248k faces in 0.13 s (vs 0.09 s at 150k),
    so the extra geometry is effectively free and keeps more of the Poisson
    detail.  Tiny floating components are removed at the same stage.

    Raises
    ------
    IngestError
        Fewer than :data:`_MIN_POINTS` points, ``open3d`` missing, or Poisson
        produced no triangles.
    """
    import trimesh

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cloud = cloud[np.all(np.isfinite(cloud), axis=1)]
    if cloud.shape[0] < _MIN_POINTS:
        raise IngestError(
            f"need at least {_MIN_POINTS} points to reconstruct a mesh, got "
            f"{cloud.shape[0]}; supply a denser point cloud or a mesh"
        )
    if int(depth) < 2:
        raise IngestError("--splat-depth must be >= 2")

    o3d = _import_open3d()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud)

    k = int(min(30, cloud.shape[0] - 1))
    supplied = None if normals is None else np.asarray(normals, dtype=np.float64)
    if (
        supplied is not None
        and supplied.shape == cloud.shape
        and np.all(np.isfinite(supplied))
        and np.any(np.linalg.norm(supplied, axis=1) > 1e-9)
    ):
        lengths = np.linalg.norm(supplied, axis=1, keepdims=True)
        pcd.normals = o3d.utility.Vector3dVector(supplied / np.maximum(lengths, 1e-12))
        logger.info("normals: using %d authored normals", cloud.shape[0])
    else:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k))
        # Consistent orientation is required for Poisson to build a closed
        # surface instead of cancelling front/back sheets.
        pcd.orient_normals_consistent_tangent_plane(k=k)
        logger.info("normals: estimated for %d points (k=%d)", cloud.shape[0], k)

    started = time.perf_counter()
    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=int(depth), scale=1.1, linear_fit=False, n_threads=1
        )
    except Exception as exc:
        raise IngestError(f"Poisson reconstruction failed: {exc}") from exc
    poisson_seconds = time.perf_counter() - started
    logger.info(
        "poisson: depth %d, %d faces in %.2fs",
        int(depth),
        int(np.asarray(mesh.triangles).shape[0]),
        poisson_seconds,
    )

    density = np.asarray(densities, dtype=np.float64)
    trimmed = bool(density.size and 0.0 < float(density_quantile) < 1.0)
    if trimmed:
        cutoff = float(np.quantile(density, float(density_quantile)))
        mesh.remove_vertices_by_mask(density < cutoff)
        logger.info(
            "trim: density cutoff %.4g removed %d vertices",
            cutoff,
            int(np.count_nonzero(density < cutoff)),
        )

    low = cloud.min(axis=0)
    high = cloud.max(axis=0)
    pad = (high - low) * _CROP_PAD
    box = o3d.geometry.AxisAlignedBoundingBox(low - pad, high + pad)
    mesh = mesh.crop(box)

    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if max_faces and int(max_faces) > 0 and len(mesh.triangles) > int(max_faces):
        before = len(mesh.triangles)
        mesh = mesh.simplify_quadric_decimation(int(max_faces))
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        logger.info(
            "simplify: %d -> %d faces (max_faces=%d)",
            before,
            len(mesh.triangles),
            int(max_faces),
        )
    # Drop floating Poisson specks before they become UV charts.  0.1% of the
    # face budget: ~250 faces at 250k, far above the <=52-face bag debris.
    mesh = _drop_small_components(
        mesh,
        min_faces=max(8, round(_MIN_COMPONENT_FRACTION * len(mesh.triangles))),
    )
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    logger.info(
        "reconstruction: %d vertices, %d faces (crop pad %.4g)",
        int(vertices.shape[0]),
        int(faces.shape[0]),
        float(pad.max()),
    )
    if faces.size == 0:
        raise IngestError(
            "Poisson reconstruction produced no triangles; the point cloud is "
            "probably degenerate or planar"
        )
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    result = _orient_outward(result)
    if trimmed:
        result = _fill_small_holes(result)
    logger.info(
        "reconstruction: watertight=%s, %d faces",
        bool(result.is_watertight),
        int(result.faces.shape[0]),
    )
    return result


# ---------------------------------------------------------------------------
# Unwrapping
# ---------------------------------------------------------------------------


def _mesh_uv_arrays(
    mesh: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(vertices, faces, uv)`` from a trimesh or MeshData-like object.

    ``uv`` is ``None`` when the mesh carries no texture coordinates, so callers
    can raise their own, more specific error.
    """
    vertices = np.asarray(getattr(mesh, "vertices", None), dtype=np.float64)
    faces = np.asarray(getattr(mesh, "faces", None), dtype=np.int64)
    if faces.ndim == 1:
        faces = faces.reshape(-1, 3)
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None) if visual is not None else None
    if uv is None:
        uv = getattr(mesh, "uvs", None)
    if uv is None:
        uv = getattr(mesh, "uv", None)
    return vertices, faces, None if uv is None else np.asarray(uv, dtype=np.float64)


def _connected_labels(count: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Union-find over ``src``/``dst`` pairs, vectorised with min-plus doubling.

    Returns one label per node (the smallest node id in its component).  No
    Python loop over the pairs: each round takes the one-hop minimum label
    across every edge, then squares that map (``f -> min(f, f[f])``), so the
    explored radius doubles every round and the whole graph resolves in
    ``O(log n)`` rounds.  A round that changes nothing means every edge joins
    equal labels, i.e. the components are final.
    """
    labels = np.arange(count, dtype=np.int64)
    if count == 0 or src.size == 0:
        return labels
    for _ in range(_MAX_UNION_ROUNDS):
        updated = labels.copy()
        np.minimum.at(updated, src, labels[dst])
        np.minimum.at(updated, dst, labels[src])
        squashed = np.minimum(updated, updated[updated])
        if np.array_equal(squashed, labels):
            break
        labels = squashed
    return labels


def count_uv_charts(mesh: object) -> int:
    """Number of UV charts (islands) in ``mesh``.

    Two face corners belong to the same chart when they share both a 3D
    position and a UV coordinate (rounded to :data:`_UV_WELD_DECIMALS`), i.e.
    a per-vertex UV atlas whose seam vertices were split.  Charts are therefore
    the connected components of that UV-welded topology -- the same "UV island"
    a DCC tool reports, and the number that matters for atlas batching.

    Works on a :class:`trimesh.Trimesh` or any object with ``vertices`` /
    ``faces`` and UVs in ``visual.uv`` / ``uvs`` (e.g.
    :class:`~spz_tex.types.MeshData`).  A mesh with no faces has 0 charts.
    """
    vertices, faces, uv = _mesh_uv_arrays(mesh)
    if faces.size == 0:
        return 0
    if uv is None:
        raise IngestError("cannot count UV charts on a mesh without UVs")
    if uv.shape[0] != vertices.shape[0] or uv.ndim != 2 or uv.shape[1] < 2:
        raise IngestError(
            "cannot count UV charts: UV count does not match the vertex count "
            f"({uv.shape[0]} UVs for {vertices.shape[0]} vertices)"
        )

    corners = faces.reshape(-1)
    keys = np.round(
        np.concatenate([vertices[corners], uv[corners, :2]], axis=1),
        _UV_WELD_DECIMALS,
    )
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    welded = np.asarray(inverse).reshape(-1, 3)
    labels = _connected_labels(
        int(welded.max()) + 1,
        np.concatenate([welded[:, 0], welded[:, 1]]),
        np.concatenate([welded[:, 1], welded[:, 2]]),
    )
    return int(np.unique(labels[welded[:, 0]]).size)


def _import_xatlas():
    try:
        import xatlas
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise IngestError(
            "unwrapping needs 'xatlas'; install it with 'pip install xatlas'"
        ) from exc
    return xatlas


def _unwrap_xatlas(mesh: trimesh.Trimesh, *, resolution: int) -> trimesh.Trimesh:
    """Run xatlas and rebuild a mesh with per-vertex UVs.

    ``resolution`` is the requested texel budget; xatlas 0.0.11 packs into the
    unit square and exposes no packing resolution, so it is accepted for API
    stability and future builds.
    """
    import trimesh

    xatlas = _import_xatlas()
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    if faces.size == 0:
        raise IngestError("cannot unwrap a mesh with no faces")
    if not np.all(np.isfinite(vertices)):
        raise IngestError("cannot unwrap a mesh whose vertices contain NaN/inf")

    try:
        result = xatlas.parametrize(vertices, faces)
    except Exception as exc:
        raise IngestError(f"xatlas could not unwrap the mesh: {exc}") from exc

    # xatlas >= 0.1 returns ``(vmapping, indices, uvs)``.  Older/newer bindings
    # expose an Atlas object with attributes; support both without pinning.
    if isinstance(result, tuple) and len(result) >= 3:
        vmapping, indices, uvs = result[0], result[1], result[2]
    else:  # pragma: no cover - Atlas-object bindings
        vmapping = getattr(result, "vmapping", None)
        indices = getattr(result, "indices", None)
        uvs = getattr(result, "vertex_uvs", None)
        if indices is not None and getattr(indices, "ndim", 1) == 1:
            indices = np.asarray(indices).reshape(-1, 3)
    if vmapping is None or indices is None or uvs is None:
        raise IngestError("xatlas returned an unrecognised parameterisation")

    vmapping = np.asarray(vmapping, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim == 1:
        indices = indices.reshape(-1, 3)
    uvs = np.asarray(uvs, dtype=np.float64)
    if uvs.ndim != 2 or uvs.shape[1] < 2:
        raise IngestError(f"xatlas returned malformed UVs (shape {uvs.shape})")
    uvs = uvs[:, :2]
    if uvs.shape[0] != vmapping.shape[0]:
        # Some bindings return UVs indexed by the *original* vertex; remap to
        # the new vertex order so the arrays always line up.
        if uvs.shape[0] != vertices.shape[0]:
            raise IngestError(
                "xatlas returned a UV array that matches neither the old nor "
                f"the new vertex count (shape {uvs.shape})"
            )
        uvs = uvs[vmapping]

    if not np.all(np.isfinite(uvs)):
        raise IngestError("xatlas produced non-finite UVs")
    uvs = np.clip(uvs, 0.0, 1.0)

    new_vertices = vertices[vmapping]
    if new_vertices.shape[0] != uvs.shape[0]:  # pragma: no cover - defensive
        raise IngestError(
            "xatlas vertex/UV counts disagree "
            f"({new_vertices.shape[0]} vertices, {uvs.shape[0]} UVs)"
        )

    rebuilt = trimesh.Trimesh(
        vertices=new_vertices,
        faces=indices,
        process=False,
    )
    rebuilt.visual = trimesh.visual.TextureVisuals(uv=uvs.astype(np.float32))
    return rebuilt


def box_project_uv(
    mesh: trimesh.Trimesh, *, margin: float = BOX_MARGIN
) -> trimesh.Trimesh:
    """Project ``mesh`` onto the six axis-aligned box directions.

    Each face is assigned to the atlas cell of its **dominant box axis**: the
    component of ``face centroid - bbox centre`` with the largest magnitude.
    The face is then projected onto the two remaining axes, normalised by the
    bounding box, and the six groups are packed into a 3x2 grid of equal cells
    inset by ``margin``.

    The axis comes from the face *position*, not its normal, on purpose: a
    marching-cubes (Poisson) surface is a staircase, so raw face normals flip
    between X/Y/Z on almost every edge -- on the bag's largest shell that left
    17,544 normal-labelled islands versus 14 position-labelled ones.  Position
    is smooth, so the six cells stay contiguous.  (The cost is texel density:
    a face whose normal disagrees with its position is projected at a glancing
    angle.  A pure normal-based split recovers the prototype's +/-50% density
    spread but brings the per-chart patchwork straight back.)

    Vertices are welded on ``(original vertex, cell)`` only, never across
    cells: a cube edge shared by a +X and a +Y face becomes two UV vertices
    with independent coordinates, which is exactly what a box unwrap needs.
    Face order is preserved and per-vertex normals are copied through.

    The mapping is fully vectorised (``np.take_along_axis`` over the face
    corner array); the only index work is the ``np.unique`` that builds the
    welded vertex/UV arrays.

    Parameters
    ----------
    mesh:
        Any triangle mesh; UVs are not required.
    margin:
        Border/gutter between the atlas edge and each cell, in UV units.

    Raises
    ------
    IngestError
        The mesh has no faces, non-finite vertices, or ``margin`` is invalid.
    """
    import trimesh

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.shape[0] == 0:
        raise IngestError("cannot box-project a mesh with no faces")
    if not np.all(np.isfinite(vertices)):
        raise IngestError("cannot box-project a mesh with NaN/inf vertices")
    margin = float(margin)
    if not 0.0 <= margin < 0.5:
        raise IngestError(f"box-projection margin must be in [0, 0.5), got {margin}")

    # -- position normalised by the bounding box ---------------------------
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    extent = high - low
    flat = extent <= 1e-12
    normalized = np.where(
        flat, 0.5, (vertices - low) / np.where(flat, 1.0, extent)
    )

    # -- per-face dominant axis -------------------------------------------
    centroids = vertices[faces].mean(axis=1)
    offset = centroids - (low + high) * 0.5
    axis = np.argmax(np.abs(offset), axis=1)
    sign = (offset[np.arange(faces.shape[0]), axis] < 0.0).astype(np.int64)
    cell = axis * 2 + sign

    # The two axes that are not the dominant one, in ascending order:
    # X -> (Y, Z), Y -> (X, Z), Z -> (X, Y).
    u_axis = np.where(axis == 0, 1, 0)
    v_axis = np.where(axis == 2, 1, 2)

    corner = normalized[faces]
    u_local = np.take_along_axis(
        corner, np.broadcast_to(u_axis[:, None], faces.shape)[:, :, None], axis=2
    )[:, :, 0]
    v_local = np.take_along_axis(
        corner, np.broadcast_to(v_axis[:, None], faces.shape)[:, :, None], axis=2
    )[:, :, 0]

    cell_width = (1.0 - 2.0 * margin) / _BOX_COLUMNS
    cell_height = (1.0 - 2.0 * margin) / _BOX_ROWS
    column = (cell % _BOX_COLUMNS)[:, None]
    row = (cell // _BOX_COLUMNS)[:, None]
    corner_u = margin + (column + u_local) * cell_width
    corner_v = margin + (row + v_local) * cell_height

    # -- weld within a cell only ------------------------------------------
    corner_keys = faces.reshape(-1) * 6 + np.repeat(cell, 3)
    unique, first, inverse = np.unique(
        corner_keys, return_index=True, return_inverse=True
    )
    new_faces = np.asarray(inverse).reshape(-1, 3)
    source_vertex = (unique // 6).astype(np.int64)
    uvs = np.stack(
        [corner_u.reshape(-1)[first], corner_v.reshape(-1)[first]], axis=1
    )

    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    if normals.shape[0] != vertices.shape[0]:  # pragma: no cover - defensive
        normals = None  # type: ignore[assignment]

    rebuilt = trimesh.Trimesh(
        vertices=vertices[source_vertex],
        faces=new_faces,
        process=False,
        vertex_normals=None if normals is None else normals[source_vertex],
    )
    rebuilt.visual = trimesh.visual.TextureVisuals(uv=uvs.astype(np.float32))
    return rebuilt


def unwrap_mesh(
    mesh: trimesh.Trimesh,
    *,
    resolution: int = 2048,
    strategy: str = "auto",
    max_charts: int | None = None,
) -> tuple[trimesh.Trimesh, str]:
    """Unwrap ``mesh`` and return ``(unwrapped, strategy_used)``.

    ``strategy_used`` is ``"xatlas"`` or ``"box"``.

    ``strategy="auto"`` runs xatlas and counts its charts with
    :func:`count_uv_charts`; the result is kept only when the chart count is
    at most ``max_charts`` (default ``max(50, faces // 200)``, because above
    that a "proper" unwrap has failed in practice).  Otherwise the mesh is
    box-projected with :func:`box_project_uv`.  If xatlas is unavailable or
    raises on the mesh, auto falls back to box projection as well.

    ``strategy="xatlas"`` and ``strategy="box"`` force one path; a forced
    xatlas failure is raised instead of being swallowed.

    The chosen strategy and chart count are logged exactly once.

    Raises
    ------
    IngestError
        Unknown strategy, a mesh with no faces, or a forced xatlas failure.
    """
    strategy_name = str(strategy).strip().lower()
    if strategy_name not in _UNWRAP_STRATEGIES:
        raise IngestError(
            f"unwrap strategy must be one of {', '.join(_UNWRAP_STRATEGIES)}, "
            f"got {strategy!r}"
        )
    faces = np.asarray(mesh.faces)
    if faces.size == 0:
        raise IngestError("cannot unwrap a mesh with no faces")
    face_count = int(faces.shape[0])
    limit = (
        max(1, int(max_charts))
        if max_charts is not None
        else max(50, face_count // 200)
    )

    if strategy_name in {"auto", "xatlas"}:
        started = time.perf_counter()
        try:
            candidate = _unwrap_xatlas(mesh, resolution=int(resolution))
        except IngestError as exc:
            if strategy_name == "xatlas":
                raise
            logger.info(
                "unwrap: xatlas unavailable/failed (%s); using box projection", exc
            )
        else:
            charts = count_uv_charts(candidate)
            if strategy_name == "xatlas" or charts <= limit:
                logger.info(
                    "unwrap: strategy=xatlas, %d charts (limit %d) for %d faces "
                    "in %.2fs",
                    charts,
                    limit,
                    face_count,
                    time.perf_counter() - started,
                )
                return candidate, "xatlas"
            logger.info(
                "unwrap: xatlas produced %d charts (> %d) for %d faces in "
                "%.2fs; falling back to box projection",
                charts,
                limit,
                face_count,
                time.perf_counter() - started,
            )

    started = time.perf_counter()
    projected = box_project_uv(mesh)
    charts = count_uv_charts(projected)
    logger.info(
        "unwrap: strategy=box, %d charts for %d faces in %.2fs",
        charts,
        face_count,
        time.perf_counter() - started,
    )
    return projected, "box"


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _load_trimesh_scene(path: Path) -> trimesh.Trimesh:
    """Load any mesh format into one transformed trimesh, keeping triangles."""
    import trimesh

    try:
        loaded = trimesh.load(str(path), force="scene", process=False)
    except Exception as exc:
        raise IngestError(f"{path.name}: could not be read ({exc})") from exc
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        merged = loaded.to_geometry()
        if isinstance(merged, trimesh.Trimesh) and len(merged.faces):
            return merged
    raise IngestError(f"{path.name}: file contains no triangles to unwrap")


def format_count(value: int) -> str:
    """Format 1234 as ``1.2k``, 412000 as ``412k`` and 1_234_567 as ``1.2M``."""
    count = int(value)
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 100_000:
        return f"{count / 1_000:.0f}k"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def load_any(
    path: str | os.PathLike[str],
    *,
    unwrap: str = "auto",
    unwrap_strategy: str = "auto",
    atlas_resolution: int = 2048,
    splat_max_points: int = 400_000,
    splat_depth: int = 9,
    splat_opacity_min: float | None = 0.05,
    report: IngestReport | None = None,
) -> MeshData:
    """Load a mesh, point cloud or gaussian splat into a UV-mapped ``MeshData``.

    Parameters
    ----------
    path:
        Input file.  Never modified.
    unwrap:
        ``"auto"`` unwraps only when the input has no UVs, ``"always"``
        re-unwraps even UV-mapped meshes, ``"never"`` raises
        :class:`~spz_tex.geometry.MissingUvError` instead of unwrapping.
    unwrap_strategy:
        ``"auto"``, ``"xatlas"`` or ``"box"`` (the CLI's ``--unwrap-strategy``),
        applied only when an unwrap actually runs.  ``"auto"`` tries xatlas and
        falls back to box projection when it fragments the surface.  Point
        clouds and splats go straight to box projection under ``"auto"``:
        Poisson output is a marching-cubes surface, the exact case xatlas
        shatters, and a trial would cost a minute on the bag before being
        discarded.
    atlas_resolution:
        Texel budget recorded for the unwrap (the CLI's ``--atlas``).
    splat_max_points:
        Deterministic cap on the points fed to Poisson.
    splat_depth:
        Poisson octree depth (higher = more detail, more time/memory).
    splat_opacity_min:
        Drop splats below this opacity (probability, not logit).  ``None``
        disables the filter.  Ignored when the input has no opacity property.
    report:
        Optional :class:`IngestReport` filled with kind/counts/timings/the
        winning unwrap strategy and its chart count.

    Raises
    ------
    IngestError
        The file cannot be classified/read or reconstruction failed.
    MissingUvError
        ``unwrap="never"`` and the input has no UVs.
    GeometryError
        A mesh parsed but yielded no usable triangles.
    """
    mode = str(unwrap).strip().lower()
    if mode not in {"auto", "always", "never"}:
        raise IngestError(
            f"unwrap must be 'auto', 'always' or 'never', got {unwrap!r}"
        )
    strategy = str(unwrap_strategy).strip().lower()
    if strategy not in _UNWRAP_STRATEGIES:
        raise IngestError(
            f"unwrap strategy must be one of {', '.join(_UNWRAP_STRATEGIES)}, "
            f"got {unwrap_strategy!r}"
        )
    src = path if isinstance(path, Path) else Path(path)
    info = report if report is not None else IngestReport()
    kind = sniff(src)
    info.kind = kind
    logger.info("ingest: %s -> %s", src.name, kind)

    if kind == "mesh":
        info.source_points = _count_mesh_vertices(src)
        if mode in {"auto", "always"}:
            try:
                mesh = geometry.load_mesh(src)
            except MissingUvError:
                if mode == "never":
                    raise
                mesh = _unwrap_file(src, info, atlas_resolution, strategy)
            else:
                info.mesh_faces = mesh.face_count
                if mode == "always":
                    mesh = _unwrap_file(src, info, atlas_resolution, strategy)
        else:
            mesh = geometry.load_mesh(src)
            info.mesh_faces = mesh.face_count
        info.note = f"{info.source_points} vertices, {info.mesh_faces} faces"
        return mesh

    if kind == "splat":
        if src.suffix.lower() == ".splat":
            points, opacity = _read_splat_binary(src)
        else:
            points, opacity = _read_splat_ply(src)
        normals = None
    else:
        points, normals = _read_point_cloud(src)
        opacity = None

    info.source_points = int(points.shape[0])

    if mode == "never":
        # Points can never carry UVs; fail before spending Poisson time.
        raise MissingUvError(
            geometry._no_uv_message(src.name)
            + "\n(point clouds and splats only get UVs through reconstruction; "
            "drop --unwrap never to allow it)"
        )

    points, opacity, normals = _clean_points(
        points,
        opacity,
        max_points=int(splat_max_points),
        opacity_min=splat_opacity_min,
        normals=normals,
    )
    logger.info("ingest: %d points after cleaning", points.shape[0])

    started = time.perf_counter()
    reconstructed = points_to_mesh(points, depth=int(splat_depth), normals=normals)
    reconstruct_seconds = time.perf_counter() - started
    info.mesh_faces = len(reconstructed.faces)

    # Poisson output is a marching-cubes surface: xatlas fragments it into
    # thousands of charts.  ``auto`` therefore picks box projection directly
    # instead of paying for a trial it would always reject.
    reconstruction_strategy = strategy
    if strategy == "auto":
        reconstruction_strategy = "box"
        logger.debug(
            "unwrap: auto selects box projection for the reconstructed "
            "marching-cubes surface"
        )

    started = time.perf_counter()
    unwrapped, strategy_used = unwrap_mesh(
        reconstructed,
        resolution=int(atlas_resolution),
        strategy=reconstruction_strategy,
    )
    info.unwrap_seconds = time.perf_counter() - started
    info.unwrapped = True
    info.unwrap_strategy = strategy_used

    mesh = geometry.mesh_data_from_trimesh(
        unwrapped,
        source_path=src,
        name=src.stem or "model",
        original_bytes=_read_bytes(src),
    )
    # Count on the final MeshData: ``mesh_data_from_trimesh`` un-welds on
    # (position, uv, normal), which can split a chart along a hard edge.
    info.charts = count_uv_charts(mesh)
    info.mesh_faces = mesh.face_count
    info.note = (
        f"{kind} reconstruction: {points.shape[0]} points -> "
        f"{reconstruct_seconds:.1f}s Poisson (depth {int(splat_depth)}) -> "
        f"{mesh.face_count} faces; geometry approximates the input, not its "
        "original surface"
    )
    logger.info("ingest: %s", info.note)
    return mesh


def _count_mesh_vertices(path: Path) -> int:
    """Cheap vertex count for the header (header walk for PLY, else trimesh)."""
    if path.suffix.lower() == ".ply":
        try:
            header = _read_ply_header(path)
            vertex = header.elements.get("vertex")
            return 0 if vertex is None else vertex.count
        except IngestError:
            return 0
    try:
        import trimesh

        loaded = trimesh.load(str(path), force="scene", process=False)
        if isinstance(loaded, trimesh.Trimesh):
            return len(loaded.vertices)
        if isinstance(loaded, trimesh.Scene):
            return sum(len(item.vertices) for item in loaded.geometry.values())
    except Exception:  # noqa: BLE001 - pragma: no cover - cosmetic count only
        return 0
    return 0


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:  # pragma: no cover - permission / handle
        return None


def _unwrap_file(
    src: Path, info: IngestReport, resolution: int, unwrap_strategy: str = "auto"
) -> MeshData:
    """Unwrap a mesh file that has no UVs and return its ``MeshData``."""
    raw = _load_trimesh_scene(src)
    info.source_points = len(raw.vertices)
    info.mesh_faces = len(raw.faces)
    started = time.perf_counter()
    unwrapped, strategy_used = unwrap_mesh(
        raw, resolution=int(resolution), strategy=unwrap_strategy
    )
    info.unwrap_seconds = time.perf_counter() - started
    info.unwrapped = True
    info.unwrap_strategy = strategy_used
    mesh = geometry.mesh_data_from_trimesh(
        unwrapped,
        source_path=src,
        name=src.stem or "model",
        original_bytes=_read_bytes(src),
    )
    # Count on the final MeshData: un-welding on (position, uv, normal) can
    # split a chart along a hard edge, and that is what gets baked.
    info.charts = count_uv_charts(mesh)
    return mesh
