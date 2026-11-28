"""Offline tests for the CPU ambient-occlusion bake.

No files, no network: meshes are built directly as :class:`MeshData`, so the
ray caster, atlas mapping and island-aware upsample are exercised in isolation.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from support import sphere_arrays

from spz_tex.aobake import apply_ao, bake_ao, upsample_ao
from spz_tex.geometry import AtlasUvLayout, compute_vertex_normals
from spz_tex.types import MeshData

# ---------------------------------------------------------------------------
# Synthetic meshes
# ---------------------------------------------------------------------------


def _packed_layout() -> AtlasUvLayout:
    """Identity single-tile layout (all meshes here have UVs in ``[0, 1]``)."""
    return AtlasUvLayout(
        tile_origin=np.zeros((1, 2), dtype=np.float32),
        tile_uv_ranges=np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
        tile_indices=[1001],
        grid=(1, 1),
        tile_keys=np.array([[0, 0]], dtype=np.int64),
    )


def _smooth_sphere(n_lat: int = 12, n_lon: int = 24) -> tuple[MeshData, AtlasUvLayout]:
    vertices, faces, uvs = sphere_arrays(n_lat=n_lat, n_lon=n_lon)
    normals = compute_vertex_normals(vertices, faces)
    mesh = MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs.astype(np.float32),
        normals=normals,
        name="sphere",
    )
    return mesh, _packed_layout()


def _l_prism_mesh() -> tuple[MeshData, AtlasUvLayout]:
    """Closed L-shaped prism: two slabs meeting in a concave inside corner.

    Every triangle gets its own little UV island (a grid of cells), so the AO
    map cannot hide the crease behind overlapping UVs and the island-aware
    behaviours are meaningful.
    """
    profile = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.4],
            [0.4, 0.4],
            [0.4, 2.0],
            [0.0, 2.0],
        ],
        dtype=np.float64,
    )
    height = 2.0
    count = profile.shape[0]
    tri_vertices: list[np.ndarray] = []

    def add_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
        tri_vertices.extend([a, b, c])

    for index in range(count):
        nxt = (index + 1) % count
        low_a = np.array([profile[index, 0], profile[index, 1], 0.0])
        low_b = np.array([profile[nxt, 0], profile[nxt, 1], 0.0])
        high_a = np.array([profile[index, 0], profile[index, 1], height])
        high_b = np.array([profile[nxt, 0], profile[nxt, 1], height])
        add_triangle(low_a, low_b, high_b)
        add_triangle(low_a, high_b, high_a)

    # Caps: fan from profile point 0 (the L polygon is star-shaped from there).
    top_centre = np.array([profile[0, 0], profile[0, 1], height])
    bottom_centre = np.array([profile[0, 0], profile[0, 1], 0.0])
    for index in range(1, count - 1):
        add_triangle(
            top_centre,
            np.array([profile[index, 0], profile[index, 1], height]),
            np.array([profile[index + 1, 0], profile[index + 1, 1], height]),
        )
        add_triangle(
            bottom_centre,
            np.array([profile[index + 1, 0], profile[index + 1, 1], 0.0]),
            np.array([profile[index, 0], profile[index, 1], 0.0]),
        )

    vertices = np.asarray(tri_vertices, dtype=np.float64)
    face_count = vertices.shape[0] // 3
    faces = np.arange(face_count * 3, dtype=np.int64).reshape(-1, 3)

    # Pack one triangle per atlas cell.
    columns = 5
    rows = int(np.ceil(face_count / columns))
    cell_w = 1.0 / columns
    cell_h = 1.0 / rows
    triangle_uv = np.array([[0.12, 0.12], [0.88, 0.12], [0.12, 0.88]])
    uvs = np.empty((vertices.shape[0], 2), dtype=np.float64)
    for face in range(face_count):
        column = face % columns
        row = face // columns
        origin = np.array([column * cell_w, row * cell_h])
        uvs[face * 3 : face * 3 + 3] = origin + triangle_uv * np.array(
            [cell_w, cell_h]
        )

    # Flat per-triangle normals (the geometry itself is flat, so this is exact).
    normals = np.empty_like(vertices)
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    normals = np.repeat(cross, 3, axis=0)

    mesh = MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs.astype(np.float32),
        normals=normals.astype(np.float32),
        name="l_prism",
    )
    return mesh, _packed_layout()


# ---------------------------------------------------------------------------
# Geometry behaviour
# ---------------------------------------------------------------------------


def test_convex_sphere_is_almost_unoccluded():
    mesh, layout = _smooth_sphere()
    ao = bake_ao(mesh, layout, res=48, samples=8, seed=0)

    assert ao.shape == (48, 48)
    assert ao.dtype == np.float32
    covered = ao < 1.0
    # A perfect convex body blocks none of its own upper hemisphere; a faceted
    # sphere only differs by chord error, so AO must read as "fully open".
    assert float(ao.mean()) > 0.9
    assert float(ao[covered].mean()) > 0.9
    assert float(ao.min()) >= 0.0


def test_concave_corner_is_clearly_darker():
    mesh, layout = _l_prism_mesh()
    # strength=1.0 exposes the raw baked visibility; the default 0.7 would
    # compress the crease towards `1 - 0.7 * (1 - raw)` for display.
    ao = bake_ao(mesh, layout, res=56, samples=16, strength=1.0, seed=0)
    covered = ao < 1.0

    assert covered.any()
    assert float(ao[covered].min()) < 0.7, (
        "the inside corner of the L prism should receive real contact shadow"
    )
    # ... while the outer, convex part of the same model stays open.
    assert float(ao[covered].max()) > 0.9


def test_background_texels_stay_unoccluded():
    # One small triangle in the bottom-left corner of the atlas.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uvs = np.array([[0.1, 0.1], [0.35, 0.1], [0.1, 0.35]], dtype=np.float32)
    normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    mesh = MeshData(
        vertices=vertices, faces=faces, uvs=uvs, normals=normals, name="tri"
    )
    ao = bake_ao(mesh, _packed_layout(), res=32, samples=4)

    assert float(ao[30, 30]) == 1.0
    assert np.all(ao[0:20, 20:] == 1.0)


# ---------------------------------------------------------------------------
# Determinism and resolution contracts
# ---------------------------------------------------------------------------


def test_fixed_seed_is_deterministic_and_other_seed_changes_map():
    mesh, layout = _l_prism_mesh()
    first = bake_ao(mesh, layout, res=40, samples=8, seed=7)
    second = bake_ao(mesh, layout, res=40, samples=8, seed=7)
    other = bake_ao(mesh, layout, res=40, samples=8, seed=8)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    difference = np.abs(first.astype(np.float64) - other.astype(np.float64))
    assert float(difference.max()) < 0.5
    assert float(difference.mean()) > 0.0


@pytest.mark.parametrize("res", [16, 33, 64])
def test_bake_ao_shape_and_range(res: int):
    mesh, layout = _smooth_sphere(n_lat=8, n_lon=16)
    ao = bake_ao(mesh, layout, res=res, samples=6)
    assert ao.shape == (res, res)
    assert ao.dtype == np.float32
    assert float(ao.min()) >= 0.0
    assert float(ao.max()) <= 1.0


def test_zero_samples_returns_unoccluded_map():
    mesh, layout = _smooth_sphere(n_lat=8, n_lon=16)
    ao = bake_ao(mesh, layout, res=24, samples=0)
    np.testing.assert_array_equal(ao, np.ones((24, 24), dtype=np.float32))


def test_strength_zero_leaves_atlas_identical():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pixels[0, 0] = pixels[0, -1] = pixels[-1, 0] = pixels[-1, -1] = (24, 24, 24)
    atlas = Image.fromarray(pixels, "RGB")

    rng_ao = np.random.default_rng(4)
    ao_map = rng_ao.random((32, 32)).astype(np.float32)
    ao_map[:4, :4] = 1.0

    result = apply_ao(atlas, ao_map, strength=0.0)
    np.testing.assert_array_equal(np.asarray(result), pixels)
    assert result.mode == "RGB"


def test_apply_ao_darkens_only_covered_pixels():
    pixels = np.full((16, 16, 3), 200, dtype=np.uint8)
    pixels[0, 0] = pixels[0, -1] = pixels[-1, 0] = pixels[-1, -1] = (24, 24, 24)
    atlas = Image.fromarray(pixels, "RGB")

    ao_map = np.ones((16, 16), dtype=np.float32)
    ao_map[4:12, 4:12] = 0.0
    result = np.asarray(apply_ao(atlas, ao_map, strength=1.0))

    # Fully occluded interior becomes black; the border stays background.
    assert tuple(result[8, 8]) == (0, 0, 0)
    assert tuple(result[0, 0]) == (24, 24, 24)
    assert tuple(result[2, 2]) == (200, 200, 200)


# ---------------------------------------------------------------------------
# Upsampling
# ---------------------------------------------------------------------------


def test_upsample_ao_preserves_range_and_size():
    rng = np.random.default_rng(11)
    coarse = rng.random((12, 12)).astype(np.float32)
    result = upsample_ao(coarse, 48)

    assert result.shape == (48, 48)
    assert result.dtype == np.float32
    assert float(result.min()) >= 0.0
    assert float(result.max()) <= 1.0
    # A smooth field must remain close to the source on average.
    assert float(np.abs(result.mean() - coarse.mean())) < 0.05


def test_upsample_ao_does_not_cross_island_bounds():
    coarse = np.empty((8, 8), dtype=np.float32)
    islands = np.zeros((8, 8), dtype=np.int32)
    coarse[:, :4] = 0.2
    coarse[:, 4:] = 0.9
    islands[:, 4:] = 1

    result = upsample_ao(
        coarse,
        32,
        valid=np.ones((8, 8), dtype=bool),
        islands=islands,
    )

    # Texels born from island 0 must stay near 0.2, island 1 near 0.9.
    assert float(result[:, :16].max()) <= 0.25
    assert float(result[:, 16:].min()) >= 0.85
    assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0


def test_upsample_ao_refuses_to_downsample():
    with pytest.raises(ValueError):
        upsample_ao(np.zeros((8, 8), dtype=np.float32), 4)


def test_ray_cap_downsamples_and_still_returns_the_requested_resolution(monkeypatch):
    from spz_tex import aobake

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uvs = np.array([[0.1, 0.1], [0.35, 0.1], [0.1, 0.35]], dtype=np.float32)
    normals = np.array([[0, 0, 1]] * 3, dtype=np.float32)
    mesh = MeshData(
        vertices=vertices, faces=faces, uvs=uvs, normals=normals, name="tri"
    )

    monkeypatch.setattr(aobake, "MAX_RAYS", 400)
    ao = aobake.bake_ao(mesh, _packed_layout(), res=64, samples=8)

    assert ao.shape == (64, 64)
    assert ao.dtype == np.float32
    assert float(ao.min()) >= 0.0 and float(ao.max()) <= 1.0
    # The coarse grid is upsampled, but texels outside the UV layout are still
    # restored to "unoccluded" rather than inheriting the nearest island.
    assert np.all(ao[0:40, 40:] == 1.0)
