"""Tests for the software texture preview renderer."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from support import write_sphere_obj

from spz_tex.coverage import frame_view
from spz_tex.geometry import build_uv_layout, load_mesh
from spz_tex.preview import (
    contact_sheet,
    render_orbit,
    render_textured,
    turntable,
)


@pytest.fixture(scope="module")
def sphere(tmp_path_factory):
    path = write_sphere_obj(
        tmp_path_factory.mktemp("preview") / "sphere.obj", n_lat=16, n_lon=32
    )
    mesh = load_mesh(path)
    return mesh, build_uv_layout(mesh)


@pytest.fixture(scope="module")
def split_atlas() -> Image.Image:
    """Left half warm, right half cool: orientation is unambiguous."""
    pixels = np.empty((64, 64, 3), dtype=np.uint8)
    pixels[:, :32] = (200, 60, 40)
    pixels[:, 32:] = (40, 90, 200)
    return Image.fromarray(pixels, "RGB")


def _front_view(mesh, size: int = 160):
    return frame_view(mesh, (0.0, 0.0, 1.0), width=size, height=size)


def test_render_is_lit_and_textured(sphere, split_atlas):
    mesh, layout = sphere
    image = render_textured(mesh, split_atlas, layout, _front_view(mesh))
    array = np.asarray(image.convert("RGB"))

    assert image.size == (160, 160)
    assert array.dtype == np.uint8
    assert float(array.std()) > 5.0

    # A textured surface must not be one flat colour; the atlas has two halves.
    colours = np.unique(array.reshape(-1, 3), axis=0)
    assert colours.shape[0] > 20

    # The backdrop is flat and exact at the corners.
    assert tuple(array[0, 0]) == (28, 28, 28)
    assert tuple(array[-1, -1]) == (28, 28, 28)


def test_unlit_centre_shows_atlas_colour(sphere, split_atlas):
    mesh, layout = sphere
    image = render_textured(
        mesh, split_atlas, layout, _front_view(mesh), shade=False
    )
    centre = np.asarray(image.convert("RGB"))[80, 80]
    # The sphere's front point is at atlas u = 0.25 (left half) under the
    # baker's UV convention.
    np.testing.assert_allclose(centre, (200, 60, 40), atol=1)


def test_orbit_returns_n_requested_images(sphere, split_atlas):
    mesh, layout = sphere
    images = render_orbit(mesh, split_atlas, layout, n=3, res=64)

    assert len(images) == 3
    assert all(image.size == (64, 64) for image in images)
    assert not np.array_equal(np.asarray(images[0]), np.asarray(images[1]))


def test_contact_sheet_geometry_for_four_images():
    images = [
        Image.new("RGB", (64, 64), colour)
        for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
    ]
    sheet = contact_sheet(images, labels=["a", "b", "c", "d"], gap=6)

    assert sheet.size == (134, 134)
    array = np.asarray(sheet)
    # Cell centres carry the pasted image colours.
    assert tuple(array[32, 32]) == (255, 0, 0)
    assert tuple(array[32, 100]) == (0, 255, 0)
    assert tuple(array[100, 32]) == (0, 0, 255)
    assert tuple(array[100, 100]) == (255, 255, 0)
    # A gutter column between the cells is the sheet background.
    assert tuple(array[32, 66]) == (18, 18, 18)


def test_turntable_writes_gif_and_none_without_path(sphere, split_atlas, tmp_path):
    mesh, layout = sphere
    assert (
        turntable(mesh, split_atlas, layout, frames=3, res=32, out_path=None)
        is None
    )

    path = turntable(
        mesh,
        split_atlas,
        layout,
        frames=5,
        res=48,
        duration_ms=40,
        out_path=tmp_path / "turntable.gif",
    )
    assert path is not None and path.is_file()

    with Image.open(path) as gif:
        assert gif.n_frames == 5
        assert gif.info.get("loop") == 0
        assert gif.info.get("duration") == 40


def test_render_is_deterministic(sphere, split_atlas):
    mesh, layout = sphere
    view = _front_view(mesh, size=96)
    first = np.asarray(render_textured(mesh, split_atlas, layout, view))
    second = np.asarray(render_textured(mesh, split_atlas, layout, view))
    np.testing.assert_array_equal(first, second)
