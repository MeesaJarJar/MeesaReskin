"""Offline tests for the ingestion front door (:mod:`spz_tex.ingest`).

Everything here is synthetic: no backend, no network, and no fixture meshes
from outside the repository.  The PLY writer below produces both plain point
clouds and 3D-Gaussian-splat layouts so classification and reconstruction can
be exercised without a real scan.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from support import write_no_uv_obj, write_sphere_obj

from spz_tex import geometry
from spz_tex.ingest import (
    IngestError,
    IngestReport,
    box_project_uv,
    count_uv_charts,
    load_any,
    points_to_mesh,
    sniff,
    unwrap_mesh,
)

#: numpy dtype -> PLY property type name.
_PLY_TYPES = {
    "f4": "float",
    "f8": "double",
    "u1": "uchar",
    "u2": "ushort",
    "u4": "uint",
    "i1": "char",
    "i2": "short",
    "i4": "int",
}


# ---------------------------------------------------------------------------
# Synthetic PLY writer
# ---------------------------------------------------------------------------


def write_ply(
    path: Path,
    properties: list[tuple[str, str]],
    columns: dict[str, np.ndarray],
) -> Path:
    """Write a binary little-endian PLY with the given vertex properties.

    ``properties`` is ``[(name, dtype), ...]`` and ``columns`` maps each name to
    its values.  The payload is written with a structured array, so no Python
    loop touches the data.
    """
    count = len(next(iter(columns.values())))
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment spz_tex test fixture",
        f"element vertex {count}",
    ]
    header.extend(
        f"property {_PLY_TYPES[dtype]} {name}" for name, dtype in properties
    )
    header.append("end_header")

    dtype = np.dtype([(name, "<" + dtype) for name, dtype in properties])
    records = np.empty(count, dtype=dtype)
    for name, _dtype in properties:
        records[name] = np.asarray(columns[name])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        records.tofile(handle)
    return path


def write_point_ply(path: Path, points: np.ndarray) -> Path:
    points = np.asarray(points, dtype=np.float64)
    return write_ply(
        path,
        [("x", "f4"), ("y", "f4"), ("z", "f4")],
        {
            "x": points[:, 0].astype(np.float32),
            "y": points[:, 1].astype(np.float32),
            "z": points[:, 2].astype(np.float32),
        },
    )


def write_splat_ply(
    path: Path, points: np.ndarray, opacity: np.ndarray | None = None
) -> Path:
    """Write a realistic 3DGS property set around ``xyz``."""
    points = np.asarray(points, dtype=np.float64)
    count = points.shape[0]
    rng = np.random.default_rng(7)
    if opacity is None:
        opacity = np.full(count, 1.0, dtype=np.float32)
    return write_ply(
        path,
        [
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
            ("f_dc_0", "f4"),
            ("f_dc_1", "f4"),
            ("f_dc_2", "f4"),
            ("opacity", "f4"),
            ("scale_0", "f4"),
            ("scale_1", "f4"),
            ("scale_2", "f4"),
            ("rot_0", "f4"),
            ("rot_1", "f4"),
            ("rot_2", "f4"),
            ("rot_3", "f4"),
        ],
        {
            "x": points[:, 0].astype(np.float32),
            "y": points[:, 1].astype(np.float32),
            "z": points[:, 2].astype(np.float32),
            "nx": np.zeros(count, dtype=np.float32),
            "ny": np.zeros(count, dtype=np.float32),
            "nz": np.zeros(count, dtype=np.float32),
            "f_dc_0": rng.normal(0.0, 0.6, count).astype(np.float32),
            "f_dc_1": rng.normal(0.0, 0.6, count).astype(np.float32),
            "f_dc_2": rng.normal(0.0, 0.6, count).astype(np.float32),
            "opacity": np.asarray(opacity, dtype=np.float32),
            "scale_0": np.full(count, -3.0, dtype=np.float32),
            "scale_1": np.full(count, -3.0, dtype=np.float32),
            "scale_2": np.full(count, -3.0, dtype=np.float32),
            "rot_0": np.full(count, 1.0, dtype=np.float32),
            "rot_1": np.zeros(count, dtype=np.float32),
            "rot_2": np.zeros(count, dtype=np.float32),
            "rot_3": np.zeros(count, dtype=np.float32),
        },
    )


def sample_sphere(count: int = 1200) -> np.ndarray:
    """Deterministic surface samples from a unit icosphere."""
    sphere = trimesh.creation.icosphere(subdivisions=3)
    points, _ = trimesh.sample.sample_surface(sphere, count, seed=0)
    return np.asarray(points, dtype=np.float64)


def six_chart_cube() -> trimesh.Trimesh:
    """A unit cube whose six faces each own a separate atlas cell.

    This is the ``expected`` side of :func:`count_uv_charts`: two triangles per
    cube face, four dedicated vertices per face, and each face's UVs confined
    to its own sixth of the atlas.
    """
    cells = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    face_corners = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (3, 7, 6, 2),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]
    vertices: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    # A 10% inset per cell leaves a gutter, so cells never share a UV corner
    # (a real packer separates charts; touching cells would weld at corners).
    inset = 0.1
    for cell, quad in zip(cells, face_corners):
        base = len(vertices)
        x0 = cell[0] / 3.0
        y0 = cell[1] / 2.0
        local_uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for corner, (u, v) in zip(quad, local_uv):
            vertices.append(corners[corner])
            u = inset + u * (1.0 - 2.0 * inset)
            v = inset + v * (1.0 - 2.0 * inset)
            uvs.append((x0 + u / 3.0, y0 + v / 2.0))
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices), faces=np.asarray(faces), process=False
    )
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.asarray(uvs, dtype=np.float64)
    )
    return mesh


def single_chart_plane() -> trimesh.Trimesh:
    """A quad whose two triangles share one UV chart."""
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    )
    return mesh


def noisy_sphere(subdivisions: int = 4, sigma: float = 0.02) -> trimesh.Trimesh:
    """Icosphere plus deterministic vertex noise, like a roughened Poisson mesh.

    Raw marching-cubes surfaces carry staircase normals; 2% radial noise on a
    5120-face icosphere is enough for xatlas to cut hundreds of charts (the
    measured threshold this fix has to catch).
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    rng = np.random.default_rng(20261125)
    mesh = sphere.copy()
    mesh.vertices = sphere.vertices + rng.normal(
        0.0, sigma, np.asarray(sphere.vertices).shape
    )
    return mesh


# ---------------------------------------------------------------------------
# sniff
# ---------------------------------------------------------------------------


def test_sniff_uv_less_and_uv_mapped_obj(tmp_path):
    assert sniff(write_no_uv_obj(tmp_path / "no_uvs.obj")) == "mesh"
    assert sniff(write_sphere_obj(tmp_path / "uvs.obj")) == "mesh"


def test_sniff_point_cloud_ply(tmp_path):
    path = write_point_ply(tmp_path / "cloud.ply", sample_sphere(50))
    assert sniff(path) == "points"


def test_sniff_gaussian_splat_ply(tmp_path):
    path = write_splat_ply(tmp_path / "splat.ply", sample_sphere(50))
    assert sniff(path) == "splat"


def test_sniff_splat_binary_layout(tmp_path):
    path = tmp_path / "scene.splat"
    # One 32-byte record: xyz float32, scale[3], rgba uint8[4], rot uint8[4].
    path.write_bytes(b"\x00" * 32)
    assert sniff(path) == "splat"
    # A truncated record is rejected with a message that names the layout.
    path.write_bytes(b"\x00" * 20)
    with pytest.raises(IngestError, match="32"):
        sniff(path)


def test_sniff_junk_file_raises(tmp_path):
    junk = tmp_path / "junk.ply"
    junk.write_bytes(b"definitely not a ply file")
    with pytest.raises(IngestError):
        sniff(junk)

    unknown = tmp_path / "junk.bin"
    unknown.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(IngestError):
        sniff(unknown)


def test_sniff_ply_never_reads_the_payload(tmp_path):
    """A header claiming millions of vertices must classify instantly."""
    path = tmp_path / "huge.ply"
    path.write_text(
        "ply\nformat binary_little_endian 1.0\n"
        "element vertex 10000000\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n",
        encoding="ascii",
    )
    assert sniff(path) == "points"
    assert path.stat().st_size < 1024


# ---------------------------------------------------------------------------
# count_uv_charts
# ---------------------------------------------------------------------------


def test_count_uv_charts_counts_six_chart_cube_atlas():
    assert count_uv_charts(six_chart_cube()) == 6


def test_count_uv_charts_counts_single_chart_plane():
    assert count_uv_charts(single_chart_plane()) == 1


def test_count_uv_charts_rejects_a_mesh_without_uvs():
    cube = trimesh.creation.box()
    with pytest.raises(IngestError, match="without UVs"):
        count_uv_charts(cube)


# ---------------------------------------------------------------------------
# box_project_uv
# ---------------------------------------------------------------------------


def test_box_project_uv_on_a_sphere_is_six_clean_charts():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    projected = box_project_uv(sphere)
    uvs = np.asarray(projected.visual.uv, dtype=np.float64)

    assert count_uv_charts(projected) == 6
    assert uvs.shape == (len(projected.vertices), 2)
    assert np.all(np.isfinite(uvs))
    assert uvs.min() >= 0.0
    assert uvs.max() <= 1.0
    assert len(projected.faces) == len(sphere.faces)
    # Face order is preserved: every face still spans the same three positions.
    np.testing.assert_allclose(
        np.sort(projected.vertices[projected.faces], axis=1),
        np.sort(sphere.vertices[sphere.faces], axis=1),
        atol=1e-9,
    )


def test_box_project_uv_preserves_authored_vertex_normals():
    sphere = trimesh.creation.icosphere(subdivisions=2)
    tangent = np.tile([0.0, 1.0, 0.0], (len(sphere.vertices), 1))
    sphere.vertex_normals = tangent

    projected = box_project_uv(sphere)

    assert np.allclose(
        np.asarray(projected.vertex_normals),
        np.tile([0.0, 1.0, 0.0], (len(projected.vertices), 1)),
    )
    # Splitting vertices per cell duplicates normals, never invents new ones.
    assert len(projected.vertices) >= len(sphere.vertices)


def test_box_project_uv_is_deterministic():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    first = box_project_uv(sphere)
    second = box_project_uv(sphere)

    np.testing.assert_array_equal(first.vertices, second.vertices)
    np.testing.assert_array_equal(first.faces, second.faces)
    np.testing.assert_array_equal(first.visual.uv, second.visual.uv)
    np.testing.assert_array_equal(first.vertex_normals, second.vertex_normals)


def test_box_project_uv_rejects_a_margin_outside_the_unit_square():
    sphere = trimesh.creation.icosphere(subdivisions=1)
    with pytest.raises(IngestError, match="margin"):
        box_project_uv(sphere, margin=0.75)


# ---------------------------------------------------------------------------
# points_to_mesh
# ---------------------------------------------------------------------------


def test_points_to_mesh_closes_a_sampled_sphere():
    points = sample_sphere(3000)
    source = trimesh.creation.icosphere(subdivisions=3)

    mesh = points_to_mesh(points, depth=7)

    assert len(mesh.faces) > 0
    assert mesh.is_watertight
    # Bounding box matches the sampled surface within 5% (Poisson can smooth
    # the very tips of the sphere, hence the tolerance).
    np.testing.assert_allclose(mesh.bounds[0], source.bounds[0], rtol=0.05, atol=0.02)
    np.testing.assert_allclose(mesh.bounds[1], source.bounds[1], rtol=0.05, atol=0.02)


def test_points_to_mesh_rejects_too_few_points():
    with pytest.raises(IngestError, match="at least"):
        points_to_mesh(np.zeros((150, 3)), depth=5)


# ---------------------------------------------------------------------------
# orientation of reconstructed shells
# ---------------------------------------------------------------------------


def test_orient_outward_flips_an_inside_out_shell():
    """Poisson can hand back an inside-out shell; the baker's facing term then
    rejects most of the visible surface.  The flip must restore it."""
    from spz_tex.ingest import _orient_outward, _signed_volume

    inside_out = trimesh.creation.icosphere(subdivisions=2)
    inside_out.invert()
    assert inside_out.volume < 0.0

    fixed = _orient_outward(inside_out)

    assert _signed_volume(
        np.asarray(fixed.vertices, dtype=np.float64),
        np.asarray(fixed.faces, dtype=np.int64),
    ) > 0.0
    assert fixed.volume > 0.0
    # Face normals now point away from the centroid.
    vertices = np.asarray(fixed.vertices)
    faces = np.asarray(fixed.faces)
    outward = vertices[faces].mean(axis=1) - vertices.mean(axis=0)
    dots = np.einsum("ij,ij->i", fixed.face_normals, outward)
    assert np.mean(dots) > 0.9


def test_orient_outward_leaves_an_outward_shell_alone():
    from spz_tex.ingest import _orient_outward

    source = trimesh.creation.icosphere(subdivisions=2)
    result = _orient_outward(source)

    np.testing.assert_array_equal(np.asarray(result.faces), np.asarray(source.faces))


# ---------------------------------------------------------------------------
# unwrap_mesh
# ---------------------------------------------------------------------------


def test_unwrap_mesh_produces_unit_uvs_without_losing_faces():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    unwrapped, strategy = unwrap_mesh(sphere, resolution=1024)
    uvs = np.asarray(unwrapped.visual.uv, dtype=np.float64)

    assert strategy == "xatlas"
    assert count_uv_charts(unwrapped) <= 12
    assert uvs.shape[0] == len(unwrapped.vertices)
    assert np.all(np.isfinite(uvs))
    assert uvs.min() >= 0.0
    assert uvs.max() <= 1.0
    assert abs(len(unwrapped.faces) - len(sphere.faces)) / len(sphere.faces) < 0.05


def test_unwrap_mesh_auto_keeps_xatlas_on_a_clean_sphere():
    unwrapped, strategy = unwrap_mesh(
        trimesh.creation.icosphere(subdivisions=4), strategy="auto"
    )

    assert strategy == "xatlas"
    assert count_uv_charts(unwrapped) <= 50


def test_unwrap_mesh_auto_switches_to_box_when_xatlas_fragments():
    noisy = noisy_sphere()
    unwrapped, strategy = unwrap_mesh(noisy, strategy="auto")

    assert strategy == "box"
    assert count_uv_charts(unwrapped) <= 12
    assert len(unwrapped.faces) == len(noisy.faces)
    uvs = np.asarray(unwrapped.visual.uv, dtype=np.float64)
    assert np.all(np.isfinite(uvs))
    assert uvs.min() >= 0.0 and uvs.max() <= 1.0


def test_unwrap_mesh_forced_strategies_are_honoured():
    clean = trimesh.creation.icosphere(subdivisions=3)
    boxed, box_strategy = unwrap_mesh(clean, strategy="box")
    assert box_strategy == "box"
    assert count_uv_charts(boxed) == 6

    # xatlas is kept even though the noisy sphere exceeds the chart limit once
    # the strategy is forced (only ``auto`` applies the limit).
    noisy = noisy_sphere()
    forced, xatlas_strategy = unwrap_mesh(noisy, strategy="xatlas")
    assert xatlas_strategy == "xatlas"
    assert count_uv_charts(forced) > max(50, len(noisy.faces) // 200)


def test_unwrap_mesh_max_charts_forces_the_fallback():
    clean = trimesh.creation.icosphere(subdivisions=3)
    unwrapped, strategy = unwrap_mesh(clean, strategy="auto", max_charts=1)

    assert strategy == "box"
    assert count_uv_charts(unwrapped) == 6


def test_unwrap_mesh_rejects_an_unknown_strategy():
    with pytest.raises(IngestError, match="strategy"):
        unwrap_mesh(trimesh.creation.icosphere(subdivisions=1), strategy="magic")


# ---------------------------------------------------------------------------
# load_any
# ---------------------------------------------------------------------------


def test_load_any_never_refuses_uv_less_mesh(tmp_path):
    path = write_no_uv_obj(tmp_path / "no_uvs.obj")
    with pytest.raises(geometry.MissingUvError, match="UV"):
        load_any(path, unwrap="never")


def test_load_any_auto_unwraps_a_uv_less_mesh(tmp_path):
    path = write_no_uv_obj(tmp_path / "no_uvs.obj")
    report = IngestReport()
    mesh = load_any(path, unwrap="auto", atlas_resolution=512, report=report)

    assert report.kind == "mesh"
    assert report.unwrapped
    assert report.unwrap_seconds > 0.0
    assert report.unwrap_strategy in {"xatlas", "box"}
    assert report.charts == count_uv_charts(mesh)
    assert mesh.uvs.shape == (mesh.vertex_count, 2)
    assert np.all(np.isfinite(mesh.uvs))
    assert mesh.uvs.min() >= 0.0 and mesh.uvs.max() <= 1.0


def test_load_any_leaves_a_uv_mapped_mesh_untouched(tmp_path):
    path = write_sphere_obj(tmp_path / "uvs.obj", n_lat=5, n_lon=10)
    expected = geometry.load_mesh(path)

    report = IngestReport()
    mesh = load_any(path, unwrap="auto", report=report)

    assert report.kind == "mesh"
    assert not report.unwrapped
    assert mesh.vertex_count == expected.vertex_count
    assert mesh.face_count == expected.face_count
    np.testing.assert_array_equal(mesh.vertices, expected.vertices)
    np.testing.assert_array_equal(mesh.uvs, expected.uvs)


def test_load_any_reconstructs_a_splat_deterministically(tmp_path):
    path = write_splat_ply(tmp_path / "splat.ply", sample_sphere(1400))

    first = load_any(path, unwrap="auto", atlas_resolution=512, splat_depth=6)
    second = load_any(path, unwrap="auto", atlas_resolution=512, splat_depth=6)

    assert first.vertex_count == second.vertex_count
    assert first.face_count == second.face_count
    np.testing.assert_array_equal(first.uvs, second.uvs)
    np.testing.assert_array_equal(first.vertices, second.vertices)


def test_load_any_point_cloud_reports_counts(tmp_path):
    path = write_point_ply(tmp_path / "cloud.ply", sample_sphere(1200))
    report = IngestReport()
    mesh = load_any(path, unwrap="auto", atlas_resolution=512, splat_depth=6, report=report)

    assert report.kind == "points"
    assert report.source_points == 1200
    assert report.mesh_faces == mesh.face_count > 0
    assert report.unwrapped
    # Poisson output is a marching-cubes surface: auto skips the xatlas trial.
    assert report.unwrap_strategy == "box"
    assert report.charts == count_uv_charts(mesh)
    assert report.charts >= 1
    assert mesh.uvs.shape == (mesh.vertex_count, 2)
    assert np.all(np.isfinite(mesh.uvs))


def test_load_any_point_cloud_supports_a_forced_xatlas_strategy(tmp_path):
    path = write_point_ply(tmp_path / "cloud.ply", sample_sphere(900))
    report = IngestReport()
    mesh = load_any(
        path,
        unwrap="auto",
        unwrap_strategy="xatlas",
        atlas_resolution=512,
        splat_depth=6,
        report=report,
    )

    assert report.unwrap_strategy == "xatlas"
    assert mesh.uvs.shape == (mesh.vertex_count, 2)


def test_uv_mapped_mesh_never_imports_xatlas_or_open3d(tmp_path):
    """The heavy ingest dependencies stay lazy for a plain UV-mapped mesh.

    xatlas/open3d may already be imported by other tests in this process, so
    the check runs in a clean subprocess.
    """
    path = write_sphere_obj(tmp_path / "uvs.obj", n_lat=5, n_lon=10)
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import json, sys\n"
        "from spz_tex.ingest import load_any\n"
        f"load_any({str(path)!r}, unwrap='auto')\n"
        "print(json.dumps([name for name in ('xatlas', 'open3d')\n"
        "                  if name in sys.modules]))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"
