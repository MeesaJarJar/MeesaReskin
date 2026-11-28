"""Tests for per-UDIM side-cars and derived PBR maps."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from support import sphere_arrays, write_sphere_obj

from spz_tex.geometry import (
    build_uv_layout,
    derive_pbr_maps,
    export_pbr_maps,
    export_texture_manifest,
    export_udim_files,
    load_mesh,
)
from spz_tex.types import MeshData


def _three_tile_mesh() -> MeshData:
    """A sphere whose UVs are split across UDIM tiles 1001, 1002 and 1003."""
    vertices, faces, uvs = sphere_arrays(n_lat=8, n_lon=12)
    tiled = uvs.copy()
    band = np.minimum(np.floor(tiled[:, 0] * 3.0).astype(np.int64), 2)
    tiled[:, 0] = tiled[:, 0] + band
    lengths = np.linalg.norm(vertices, axis=1, keepdims=True)
    normals = vertices / np.maximum(lengths, 1e-12)
    return MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces,
        uvs=tiled.astype(np.float32),
        normals=normals.astype(np.float32),
        name="udim_sphere",
    )


def _tiled_atlas() -> Image.Image:
    pixels = np.zeros((128, 128, 3), dtype=np.uint8)
    pixels[:, :] = (20, 20, 20)
    pixels[:64, :64] = (200, 10, 10)  # tile 1001
    pixels[:64, 64:] = (10, 200, 10)  # tile 1002
    pixels[64:, :64] = (10, 10, 200)  # tile 1003
    pixels[64:, 64:] = (90, 90, 90)  # unused fourth grid cell
    # Break up the flat blocks so nothing can accidentally be uniform.
    pixels[::8, ::8] = np.roll(pixels, 3, axis=0)[::8, ::8]
    return Image.fromarray(pixels, "RGB")


def test_udim_split_reconstructs_atlas_exactly(tmp_path):
    mesh = _three_tile_mesh()
    layout = build_uv_layout(mesh)
    assert layout.tile_count == 3
    assert layout.grid == (2, 2)

    atlas = _tiled_atlas()
    paths = export_udim_files(mesh, atlas, layout, tmp_path, "udim")
    assert [path.name for path in paths] == [
        "udim.1001.png",
        "udim.1002.png",
        "udim.1003.png",
    ]

    manifest_path = tmp_path / "udim.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rebuilt = np.zeros((128, 128, 3), dtype=np.uint8)
    used = np.zeros((128, 128), dtype=bool)
    for tile, expected_udim in zip(manifest["tiles"], (1001, 1002, 1003)):
        assert tile["udim"] == expected_udim
        left, top, right, bottom = tile["atlas_pixel_rect"]
        with Image.open(tmp_path / tile["file"]) as piece:
            rebuilt[top:bottom, left:right] = np.asarray(piece.convert("RGB"))
        used[top:bottom, left:right] = True

    # A 3-tile layout packs into a 2x2 grid, so the unused fourth cell is not
    # exported; every exported pixel must nevertheless be exact.
    assert int(used.sum()) == 3 * 64 * 64
    np.testing.assert_array_equal(rebuilt[used], np.asarray(atlas)[used])


def test_manifest_lists_tiles_in_order(tmp_path):
    mesh = _three_tile_mesh()
    layout = build_uv_layout(mesh)
    atlas = _tiled_atlas()
    export_udim_files(mesh, atlas, layout, tmp_path, "ordered")

    manifest = json.loads(
        (tmp_path / "ordered.json").read_text(encoding="utf-8")
    )
    assert manifest["tile_count"] == 3
    assert manifest["grid"] == [2, 2]
    assert manifest["udim"] is True
    assert [tile["udim"] for tile in manifest["tiles"]] == [1001, 1002, 1003]
    assert all(tile["resolution"] == [64, 64] for tile in manifest["tiles"])
    assert manifest["atlas"] == {"width": 128, "height": 128}
    first_range = manifest["tiles"][0]["uv_range"]
    assert first_range[0] <= first_range[2]
    assert first_range[1] <= first_range[3]


def test_single_tile_writes_base_png_and_manifest(tmp_path):
    path = write_sphere_obj(tmp_path / "sphere.obj", n_lat=8, n_lon=12)
    mesh = load_mesh(path)
    layout = build_uv_layout(mesh)
    assert not layout.udim

    atlas = Image.new("RGB", (64, 64), (30, 120, 200))
    paths = export_udim_files(mesh, atlas, layout, tmp_path, "single")

    assert [item.name for item in paths] == ["single.1001.png"]
    assert (tmp_path / "single.json").is_file()
    with Image.open(paths[0]) as piece:
        np.testing.assert_array_equal(
            np.asarray(piece.convert("RGB")), np.asarray(atlas)
        )

    manifest = json.loads((tmp_path / "single.json").read_text(encoding="utf-8"))
    assert manifest["udim"] is False
    assert manifest["tile_count"] == 1
    assert manifest["tiles"][0]["udim"] == 1001
    assert manifest["tiles"][0]["resolution"] == [64, 64]

    # The standalone writer can produce the manifest without an atlas too.
    standalone = export_texture_manifest(
        mesh, layout, tmp_path / "standalone.json"
    )
    assert standalone.is_file()
    payload = json.loads(standalone.read_text(encoding="utf-8"))
    assert payload["tiles"][0]["resolution"] is None


def test_derive_pbr_maps_sizes_and_ranges():
    pixels = np.zeros((96, 96, 3), dtype=np.uint8)
    pixels[:48, :] = (250, 250, 20)  # bright, saturated yellow
    pixels[48:, :] = (40, 40, 40)  # dark grey
    atlas = Image.fromarray(pixels, "RGB")

    maps = derive_pbr_maps(atlas)
    assert set(maps) == {"roughness", "height", "metallic"}
    for image in maps.values():
        assert isinstance(image, Image.Image)
        assert image.mode == "L"
        assert image.size == atlas.size

    roughness = np.asarray(maps["roughness"])
    assert roughness.min() >= 89
    assert roughness.max() <= 242

    metallic = np.asarray(maps["metallic"])
    assert np.count_nonzero(metallic) <= int(np.ceil(0.05 * metallic.size))
    assert np.count_nonzero(metallic) > 0

    flat = np.asarray(derive_pbr_maps(atlas, metallic="none")["metallic"])
    assert np.count_nonzero(flat) == 0

    zero_cap = np.asarray(derive_pbr_maps(atlas, metallic=0.0)["metallic"])
    assert np.count_nonzero(zero_cap) == 0


def test_export_pbr_maps_writes_expected_names(tmp_path):
    atlas = Image.new("RGB", (40, 32), (120, 130, 140))
    maps = derive_pbr_maps(atlas)
    paths = export_pbr_maps(maps, tmp_path, "mat")

    assert [path.name for path in paths] == [
        "mat_roughness.png",
        "mat_height.png",
        "mat_metallic.png",
    ]
    for path in paths:
        assert path.is_file()
        with Image.open(path) as image:
            assert image.mode == "L"
            assert image.size == (40, 32)


def test_derive_pbr_maps_rejects_bad_metallic_mode():
    atlas = Image.new("RGB", (8, 8), (10, 20, 30))
    with pytest.raises(ValueError):
        derive_pbr_maps(atlas, metallic="sometimes")
