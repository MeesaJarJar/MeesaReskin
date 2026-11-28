"""Offline tests for :mod:`spz_tex.retopo` (decimate + texture reprojection).

Everything is synthetic and deterministic: a latitude/longitude colour ramp is
baked into the UVs of a UV-sphere, the sphere is retopologised, and the *new*
mesh is sampled at the same world points as the old one.  No backend, no
network, no ``rtree`` (trimesh's ``proximity`` module needs it and it is not a
project dependency).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from support import sphere_arrays

from spz_tex.geometry import build_uv_layout, mesh_data_from_trimesh
from spz_tex.ingest import box_project_uv
from spz_tex.project import UvBaker
from spz_tex.retopo import RetopoReport, retopo
from spz_tex.types import MeshData

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = np.asarray((24, 24, 24), dtype=np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mesh_from_arrays(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray
) -> MeshData:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)
    return mesh_data_from_trimesh(mesh, normalize=True)


def _ramp_atlas(size: int = 512) -> Image.Image:
    """Colour ramp keyed to UV: R = u, G = v (image row flipped)."""
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float32)
    red = cols / (size - 1) * 255.0
    green = (1.0 - rows / (size - 1)) * 255.0
    blue = np.full_like(red, 128.0)
    return Image.fromarray(
        np.clip(np.stack([red, green, blue], axis=-1), 0, 255).astype(np.uint8),
        "RGB",
    )


def _surface_samples(
    mesh: MeshData, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Independent area-weighted sampler used only by the assertions."""
    rng = np.random.default_rng(seed)
    tri = np.asarray(mesh.vertices, np.float64)[mesh.faces]
    tri_uv = np.asarray(mesh.uvs, np.float64)[mesh.faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    cdf = np.cumsum(area)
    pick = np.searchsorted(cdf, rng.random(count) * cdf[-1], side="right")
    pick = np.clip(pick, 0, tri.shape[0] - 1)
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    bary = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
    return (
        np.einsum("ni,nij->nj", bary, tri[pick]),
        np.einsum("ni,nij->nj", bary, tri_uv[pick]),
    )


def _bilinear(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Top-left-origin bilinear sampler (same convention as the preview)."""
    height, width = texture.shape[:2]
    x = np.clip(uv[:, 0] * width - 0.5, 0.0, width - 1.0)
    y = np.clip(uv[:, 1] * height - 0.5, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[:, None].astype(np.float32)
    fy = (y - y0)[:, None].astype(np.float32)
    top = texture[y0, x0] * (1 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1 - fx) + texture[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def _colours_at_world_points(
    mesh: MeshData,
    layout,
    atlas: Image.Image,
    points: np.ndarray,
    *,
    seed: int,
    dense: int = 400_000,
) -> np.ndarray:
    """Appearance of ``mesh`` at ``points``: nearest dense surface sample."""
    positions, uvs = _surface_samples(mesh, dense, seed)
    _, nearest = cKDTree(positions).query(points, workers=-1)
    image_uv, _ = layout.map_uv_image(uvs[nearest])
    texture = np.asarray(atlas.convert("RGB"), dtype=np.float32)
    return _bilinear(texture, image_uv)


def _plane_mesh(cells: int = 16) -> MeshData:
    """Open grid plane in the XZ plane with UVs covering the unit square."""
    coords = np.linspace(-1.0, 1.0, cells + 1)
    vertices: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    for i, z in enumerate(coords):
        for j, x in enumerate(coords):
            vertices.append((float(x), 0.0, float(z)))
            uvs.append((j / cells, i / cells))
    stride = cells + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(cells):
        for j in range(cells):
            a = i * stride + j
            faces.append((a, a + 1, a + stride + 1))
            faces.append((a, a + stride + 1, a + stride))
    return _mesh_from_arrays(
        np.asarray(vertices, np.float64),
        np.asarray(faces, np.int64),
        np.asarray(uvs, np.float64),
    )


@pytest.fixture(scope="module")
def sphere() -> MeshData:
    return _mesh_from_arrays(*sphere_arrays(n_lat=48, n_lon=96))  # 9216 faces


@pytest.fixture(scope="module")
def sphere_atlas() -> Image.Image:
    return _ramp_atlas(512)


@pytest.fixture(scope="module")
def retopo_5k(sphere, sphere_atlas):
    layout = build_uv_layout(sphere)
    return retopo(
        sphere,
        sphere_atlas,
        layout,
        target_faces=5000,
        samples=400_000,
        atlas_size=512,
        seed=0,
    )


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------


def test_report_and_low_poly_counts(sphere, retopo_5k):
    _, atlas, layout, report = retopo_5k
    assert isinstance(report, RetopoReport)
    assert report.faces_before == sphere.face_count
    assert report.faces_after < report.faces_before
    assert report.faces_after <= 5000
    assert report.charts > 0
    assert report.samples == 400_000
    assert report.seconds > 0.0

    assert atlas.mode == "RGB"
    assert atlas.size == (512, 512)
    assert layout.tile_count == 1


def test_transfer_covers_the_atlas(retopo_5k):
    """Every UV-covered texel of the new atlas must be painted."""
    mesh, atlas, layout, _ = retopo_5k
    pixels = np.asarray(atlas, dtype=np.float32)
    painted = np.abs(pixels - BACKGROUND).sum(axis=2) > 3.0
    assert painted.mean() > 0.5

    covered = UvBaker(mesh, layout, size=512).uv_covered_mask()
    assert covered.any()
    assert not np.any(covered & ~painted), "unpainted texels inside the UV layout"


def test_texture_fidelity_at_matching_world_points(
    sphere, sphere_atlas, retopo_5k
):
    """≥90% of texels stay within ±12/255 of the source at the same point."""
    new_mesh, new_atlas, new_layout, _ = retopo_5k
    old_layout = build_uv_layout(sphere)

    probe_positions, probe_uvs = _surface_samples(sphere, 2000, seed=101)
    old_uv, _ = old_layout.map_uv_image(probe_uvs)
    old_colours = _bilinear(
        np.asarray(sphere_atlas.convert("RGB"), np.float32), old_uv
    )
    new_colours = _colours_at_world_points(
        new_mesh, new_layout, new_atlas, probe_positions, seed=202
    )

    error = np.abs(new_colours - old_colours).mean(axis=1)
    within = float(np.mean(error <= 12.0))
    assert within >= 0.90, (
        f"only {within:.1%} of texels within 12/255 "
        f"(mean error {error.mean():.2f}, p95 {np.percentile(error, 95):.2f})"
    )
    assert error.mean() < 6.0


def test_determinism(sphere, sphere_atlas):
    layout = build_uv_layout(sphere)
    kwargs = {
        "target_faces": 1200,
        "samples": 60_000,
        "atlas_size": 256,
        "seed": 7,
    }
    first = retopo(sphere, sphere_atlas, layout, **kwargs)
    second = retopo(sphere, sphere_atlas, layout, **kwargs)

    assert np.array_equal(
        np.asarray(first[1]), np.asarray(second[1])
    ), "two identical calls produced different atlases"
    assert np.array_equal(first[0].vertices, second[0].vertices)
    assert np.array_equal(first[0].faces, second[0].faces)
    assert np.array_equal(first[0].uvs, second[0].uvs)
    # ``seconds`` is wall time and legitimately differs; everything else must
    # be identical.
    for field in ("faces_before", "faces_after", "charts", "samples"):
        assert getattr(first[3], field) == getattr(second[3], field)


@pytest.mark.parametrize("target", [0, 50, 99])
def test_target_faces_below_minimum_is_rejected(sphere, sphere_atlas, target):
    with pytest.raises(ValueError, match=">= 100"):
        retopo(sphere, sphere_atlas, build_uv_layout(sphere), target_faces=target)


@pytest.mark.parametrize("offset", [0, 1, 1000])
def test_target_faces_not_below_current_is_rejected(
    sphere, sphere_atlas, offset
):
    target = sphere.face_count + offset
    with pytest.raises(ValueError, match="below the mesh"):
        retopo(sphere, sphere_atlas, build_uv_layout(sphere), target_faces=target)


def test_samples_must_be_positive(sphere, sphere_atlas):
    with pytest.raises(ValueError, match="samples"):
        retopo(
            sphere,
            sphere_atlas,
            build_uv_layout(sphere),
            target_faces=1000,
            samples=0,
        )


def test_open_plane_does_not_crash(sphere_atlas):
    """A mesh with a boundary (no closed surface) is a supported input."""
    plane = _plane_mesh(16)  # 512 faces, open
    low, atlas, layout, report = retopo(
        plane,
        sphere_atlas,
        build_uv_layout(plane),
        target_faces=150,
        samples=40_000,
        atlas_size=256,
        seed=3,
    )
    assert report.faces_before == plane.face_count
    assert report.faces_after <= 150
    assert report.faces_after < report.faces_before
    assert report.charts > 0
    assert atlas.size == (256, 256)
    assert layout.tile_count == 1
    # The decimated plane still spans the same world-space extent.
    assert np.ptp(low.vertices[:, 0]) == pytest.approx(
        np.ptp(plane.vertices[:, 0]), rel=0.05
    )


def test_closed_surface_stays_closed(sphere_atlas):
    """A watertight input must still be watertight after the collapse.

    ``new.vertices``/``new.faces`` are un-welded at the new UV seams, so the
    check welds by position first: that is the surface, not the index buffer.
    """
    solid = trimesh.creation.icosphere(subdivisions=3)  # 1280 faces
    assert solid.is_watertight
    mesh = mesh_data_from_trimesh(box_project_uv(solid), normalize=True)
    low, _, _, report = retopo(
        mesh,
        sphere_atlas,
        build_uv_layout(mesh),
        target_faces=400,
        samples=50_000,
        atlas_size=256,
        seed=2,
    )
    welded = trimesh.Trimesh(low.vertices, low.faces, process=True)
    assert welded.is_watertight
    assert welded.body_count == 1
    assert report.faces_after == 400


def test_non_manifold_mesh_falls_back_when_open3d_stalls(sphere_atlas):
    """open3d refuses to collapse non-manifold soup; trimesh must step in."""
    solid = trimesh.creation.icosphere(subdivisions=3)  # 1280 faces
    mesh = mesh_data_from_trimesh(box_project_uv(solid), normalize=True)
    # Duplicate every other triangle with the opposite winding: every copied
    # edge becomes non-manifold, and open3d's quadric returns the input
    # unchanged instead of simplifying it.
    mesh.faces = np.vstack(
        [mesh.faces, mesh.faces[::2][:, ::-1]]
    ).astype(np.int64)

    _, atlas, _, report = retopo(
        mesh,
        sphere_atlas,
        build_uv_layout(mesh),
        target_faces=100,
        samples=40_000,
        atlas_size=256,
        seed=4,
    )
    assert report.faces_after <= 110
    assert report.faces_after < report.faces_before
    assert report.charts > 0
    assert atlas.size == (256, 256)


def test_open3d_is_not_imported_by_importing_retopo():
    """The decimator must be lazy: importing the module must not touch Open3D."""
    code = (
        "import sys; import spz_tex.retopo; "
        "print('open3d' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", result.stdout
