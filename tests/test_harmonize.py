"""Offline tests for cross-view colour harmonisation and seam blending.

Everything here is synthetic: no diffusion backend, no mesh files beyond a
tiny generated sphere.  The two units under test are
:mod:`spz_tex.harmonize` (``match_colour`` / ``harmonize_view``) and
:meth:`spz_tex.project.UvBaker.finalize_seams` / ``UvBaker.add(harmonize=...)``.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from support import write_sphere_obj

from spz_tex.coverage import frame_view
from spz_tex.geometry import build_uv_layout, load_mesh
from spz_tex.harmonize import MIN_OVERLAP_FRACTION, harmonize_view, match_colour
from spz_tex.project import UvBaker
from spz_tex.renderer import render_view
from spz_tex.types import MeshData

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _texture(size: int = 64, seed: int = 7) -> np.ndarray:
    """A deterministic, mid-range, non-flat ``uint8`` RGB image."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    x = xs / max(size - 1, 1)
    y = ys / max(size - 1, 1)
    rgb = np.empty((size, size, 3), dtype=np.float64)
    for channel in range(3):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        frequency = rng.uniform(2.0, 5.0)
        rgb[..., channel] = 0.5 + 0.22 * np.sin(
            2.0 * np.pi * frequency * (x * np.cos(angle) + y * np.sin(angle))
        )
    return np.clip(np.rint(rgb * 255.0), 40.0, 215.0).astype(np.uint8)


def _warm_shift(rgb: np.ndarray, gain=(1.06, 1.0, 0.94)) -> np.ndarray:
    shifted = rgb.astype(np.float64) * np.asarray(gain, dtype=np.float64)
    return np.clip(np.rint(shifted), 0.0, 255.0).astype(np.uint8)


def _plane_mesh() -> MeshData:
    """One quad in the z=0 plane with UVs filling the atlas."""
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32
    )
    normals = np.zeros((4, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    return MeshData(vertices=vertices, faces=faces, uvs=uvs, normals=normals)


def _two_tile_mesh() -> MeshData:
    """Two quads whose UVs live in UDIM tiles 1001 and 1002."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.01, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.01, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32
    )
    uvs = np.array(
        [
            [0.1, 0.1],
            [0.9, 0.1],
            [0.9, 0.9],
            [0.1, 0.9],
            [1.1, 0.1],
            [1.9, 0.1],
            [1.9, 0.9],
            [1.1, 0.9],
        ],
        dtype=np.float32,
    )
    normals = np.zeros((8, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    return MeshData(vertices=vertices, faces=faces, uvs=uvs, normals=normals)


def _set_state(
    baker: UvBaker,
    colour: np.ndarray,
    dominant: np.ndarray,
    weight: np.ndarray | None = None,
) -> None:
    """Inject an accumulation state into a baker (test-only shortcut)."""
    size = baker.size
    assert colour.shape == (size, size, 3)
    if weight is None:
        weight = np.ones((size, size), dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    baker._weight_sum = weight
    baker._color_sum = (colour * weight[..., None]).astype(np.float32)
    baker._dominant_index = np.asarray(dominant, dtype=np.int16)


def _two_colour_state(size: int = 48):
    left = np.array([0.20, 0.55, 0.20], dtype=np.float32)
    right = np.array([0.80, 0.30, 0.10], dtype=np.float32)
    colour = np.empty((size, size, 3), dtype=np.float32)
    mid = size // 2
    colour[:, :mid] = left
    colour[:, mid:] = right
    dominant = np.zeros((size, size), dtype=np.int16)
    dominant[:, mid:] = 1
    return colour, dominant, left, right, mid


def _result_rgb(baker: UvBaker) -> np.ndarray:
    return np.asarray(baker.result(dilate_px=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# match_colour
# ---------------------------------------------------------------------------


def test_match_colour_reinhard_pulls_mean_back():
    reference = _texture()
    source = _warm_shift(reference)

    matched = match_colour(source, reference)

    assert matched.dtype == np.uint8
    before = np.abs(
        source.astype(np.float64).mean(axis=(0, 1))
        - reference.astype(np.float64).mean(axis=(0, 1))
    )
    after = np.abs(
        matched.astype(np.float64).mean(axis=(0, 1))
        - reference.astype(np.float64).mean(axis=(0, 1))
    )
    assert before.max() > 4.0, "test fixture must actually be warm-shifted"
    assert after.max() <= 2.0, f"mean error {after.round(2)} exceeds 2/255"


def test_match_colour_histogram_pulls_mean_back():
    reference = _texture(seed=11)
    source = _warm_shift(reference, (1.08, 1.0, 0.92))

    matched = match_colour(source, reference, method="histogram")

    error = np.abs(
        matched.astype(np.float64).mean(axis=(0, 1))
        - reference.astype(np.float64).mean(axis=(0, 1))
    )
    assert error.max() <= 2.0


def test_match_colour_strength_zero_is_identity():
    source = _texture()
    reference = _warm_shift(source)

    matched = match_colour(source, reference, strength=0.0)

    assert np.array_equal(matched, source)
    assert matched.dtype == source.dtype


def test_match_colour_tiny_mask_is_identity():
    source = _texture()
    reference = _warm_shift(source)
    mask = np.zeros(source.shape[:2], dtype=bool)
    mask[0, 0] = True

    matched = match_colour(source, reference, mask=mask)

    assert np.array_equal(matched, source)


def test_match_colour_accepts_float_zero_to_one():
    reference = _texture().astype(np.float32) / 255.0
    source = (_texture().astype(np.float32) / 255.0) * np.array(
        [1.05, 1.0, 0.95], dtype=np.float32
    )

    matched = match_colour(source, reference)

    assert matched.dtype == np.float32
    assert 0.0 <= float(matched.min()) and float(matched.max()) <= 1.0
    error = np.abs(matched.mean(axis=(0, 1)) - reference.mean(axis=(0, 1)))
    assert float(error.max()) <= 2.0 / 255.0


# ---------------------------------------------------------------------------
# harmonize_view
# ---------------------------------------------------------------------------


def _identity_uv(size: int) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    uv = np.empty((size, size, 2), dtype=np.float64)
    uv[..., 0] = (xs + 0.5) / size
    uv[..., 1] = (ys + 0.5) / size
    return uv


def test_harmonize_view_small_overlap_leaves_art_untouched():
    size = 64
    reference = _texture(size)
    art = Image.fromarray(_warm_shift(reference), "RGB")
    uv = _identity_uv(size)

    mask = np.zeros((size, size), dtype=bool)
    allowed = int((MIN_OVERLAP_FRACTION * size * size) / 2.0)
    mask.reshape(-1)[:allowed] = True

    out = harmonize_view(art, reference, np.ones((size, size)), uv, mask)

    assert np.array_equal(np.asarray(out), np.asarray(art))


def test_harmonize_view_reduces_colour_distance():
    size = 64
    reference = _texture(size, seed=3)
    art = Image.fromarray(_warm_shift(reference), "RGB")
    uv = _identity_uv(size)
    weight = np.ones((size, size))
    mask = np.ones((size, size), dtype=bool)

    out = harmonize_view(art, reference, weight, uv, mask)
    out_rgb = np.asarray(out, dtype=np.float64)
    art_rgb = np.asarray(art, dtype=np.float64)

    before = float(np.abs(art_rgb - reference.astype(np.float64)).mean())
    after = float(np.abs(out_rgb - reference.astype(np.float64)).mean())
    assert after < before * 0.5, f"harmonisation did not help: {before} -> {after}"


def test_harmonize_view_reference_uses_only_written_texels():
    size = 64
    written = np.array([100.0, 150.0, 200.0])
    unwritten = np.array([250.0, 250.0, 20.0])
    atlas = np.empty((size, size, 3), dtype=np.float64)
    atlas[:, : size // 2] = written
    atlas[:, size // 2 :] = unwritten

    art = Image.new("RGB", (size, size), (205, 125, 80))
    uv = _identity_uv(size)
    weight = np.zeros((size, size))
    weight[:, : size // 2] = 1.0
    mask = np.ones((size, size), dtype=bool)

    out = np.asarray(
        harmonize_view(art, atlas, weight, uv, mask, strength=1.0)
    )
    mean = out.reshape(-1, 3).mean(axis=0)

    assert np.abs(mean - written).max() < 8.0
    mixture = 0.5 * (written + unwritten)
    assert np.abs(mean - written).max() < np.abs(mean - mixture).max()


# ---------------------------------------------------------------------------
# finalize_seams
# ---------------------------------------------------------------------------


def test_finalize_seams_reduces_a_colour_step():
    size = 48
    mesh = _plane_mesh()
    baker = UvBaker(mesh, build_uv_layout(mesh), size)
    colour, dominant, left, right, mid = _two_colour_state(size)
    _set_state(baker, colour, dominant)

    before = _result_rgb(baker)
    baker.finalize_seams()
    after = _result_rgb(baker)

    step_before = float(np.abs(before[:, mid - 1] - before[:, mid]).max())
    step_after = float(np.abs(after[:, mid - 1] - after[:, mid]).max())
    assert step_after < step_before * 0.6, (step_before, step_after)

    ideal = (left + right) * 0.5 * 255.0
    near = slice(mid - 8, mid + 8)
    mae_before = float(np.abs(before[:, near] - ideal).mean())
    mae_after = float(np.abs(after[:, near] - ideal).mean())
    assert mae_after < mae_before, (mae_before, mae_after)

    # Detail away from the band must be untouched.
    assert np.array_equal(after[:, : mid - 8], before[:, : mid - 8])
    assert np.array_equal(after[:, mid + 8 :], before[:, mid + 8 :])


def test_finalize_seams_is_noop_with_one_view():
    size = 32
    mesh = _plane_mesh()
    baker = UvBaker(mesh, build_uv_layout(mesh), size)
    colour, _dominant, _left, _right, _mid = _two_colour_state(size)
    _set_state(baker, colour, np.zeros((size, size), dtype=np.int16))
    original = baker._color_sum.copy()

    baker.finalize_seams()

    assert np.array_equal(baker._color_sum, original)


@pytest.mark.parametrize("kwargs", [{"iterations": 0}, {"band_px": 0}])
def test_finalize_seams_is_noop_when_disabled(kwargs):
    size = 32
    mesh = _plane_mesh()
    baker = UvBaker(mesh, build_uv_layout(mesh), size)
    colour, dominant, _left, _right, _mid = _two_colour_state(size)
    _set_state(baker, colour, dominant)
    original = baker._color_sum.copy()

    baker.finalize_seams(**kwargs)

    assert np.array_equal(baker._color_sum, original)


def test_finalize_seams_is_deterministic():
    size = 32
    mesh = _plane_mesh()
    layout = build_uv_layout(mesh)
    colour, dominant, _left, _right, _mid = _two_colour_state(size)

    first = UvBaker(mesh, layout, size)
    second = UvBaker(mesh, layout, size)
    _set_state(first, colour, dominant)
    _set_state(second, colour, dominant)

    first.finalize_seams(iterations=16)
    second.finalize_seams(iterations=16)

    assert np.array_equal(first._color_sum, second._color_sum)


def test_finalize_seams_does_not_leak_across_udim_tiles():
    size = 32
    mesh = _two_tile_mesh()
    layout = build_uv_layout(mesh)
    assert layout.tile_count == 2
    baker = UvBaker(mesh, layout, size)

    left = np.array([0.15, 0.55, 0.15], dtype=np.float32)
    right = np.array([0.85, 0.30, 0.10], dtype=np.float32)
    colour = np.empty((size, size, 3), dtype=np.float32)
    mid = size // 2
    colour[:, :mid] = left
    colour[:, mid:] = right
    dominant = np.zeros((size, size), dtype=np.int16)
    dominant[:, mid:] = 1
    _set_state(baker, colour, dominant)
    original = baker._color_sum.copy()

    baker.finalize_seams()

    # The two tiles are uniform in dominance, so there is no *intra-tile*
    # boundary band; the colour difference at the tile edge must survive
    # untouched rather than being smeared across the tile border.
    assert np.array_equal(baker._color_sum, original)


# ---------------------------------------------------------------------------
# add(harmonize=True)
# ---------------------------------------------------------------------------


def _flat(colour: tuple[int, int, int], size: int = 64) -> Image.Image:
    return Image.new("RGB", (size, size), colour)


def _sphere_setup(tmp_path, *, size: int = 96, res: int = 48):
    path = write_sphere_obj(tmp_path / "sphere.obj", n_lat=6, n_lon=12)
    mesh = load_mesh(path)
    layout = build_uv_layout(mesh)
    views = [
        frame_view(mesh, direction, fov_y_deg=40.0, margin=1.15, width=res, height=res)
        for direction in ([1.0, 0.15, 0.0], [0.0, 0.15, 1.0])
    ]
    renders = [render_view(mesh, view) for view in views]
    return mesh, layout, views, renders


def test_add_harmonize_single_view_is_byte_identical(tmp_path):
    mesh, layout, views, renders = _sphere_setup(tmp_path)
    art = _flat((205, 125, 80))

    plain = UvBaker(mesh, layout, 96)
    plain.add(views[0], renders[0], art)
    harmonised = UvBaker(mesh, layout, 96)
    harmonised.add(views[0], renders[0], art, harmonize=True)

    assert np.array_equal(
        np.asarray(plain.result(dilate_px=0)),
        np.asarray(harmonised.result(dilate_px=0)),
    )


def test_add_harmonize_changes_only_new_view_region(tmp_path):
    mesh, layout, views, renders = _sphere_setup(tmp_path)
    warm = _flat((205, 125, 80))
    cool = _flat((80, 140, 205))

    plain = UvBaker(mesh, layout, 96)
    plain.add(views[0], renders[0], warm)
    plain.add(views[1], renders[1], cool)

    harmonised = UvBaker(mesh, layout, 96)
    harmonised.add(views[0], renders[0], warm)
    harmonised.add(views[1], renders[1], cool, harmonize=True)

    # Footprint of the second view on its own, for the "only where the
    # harmonised view writes" check.
    footprint = UvBaker(mesh, layout, 96)
    footprint.add(views[1], renders[1], cool)
    second_view = footprint.weight_map() > 0.0

    plain_rgb = np.asarray(plain.result(dilate_px=0), dtype=np.int16)
    harmonised_rgb = np.asarray(harmonised.result(dilate_px=0), dtype=np.int16)
    changed = np.any(plain_rgb != harmonised_rgb, axis=2)

    assert int(np.count_nonzero(changed)) > 0, "harmonisation had no effect"
    assert not np.any(changed & ~second_view), (
        "harmonisation touched texels the new view never wrote"
    )
    # The first view's exclusive territory is untouched, i.e. the change is
    # confined to the region where a new view meets the existing bake.
    assert np.array_equal(
        np.asarray(plain.result(dilate_px=0))[~second_view],
        np.asarray(harmonised.result(dilate_px=0))[~second_view],
    )


def test_add_harmonize_composes_with_uv_mask(tmp_path):
    mesh, layout, views, renders = _sphere_setup(tmp_path)
    warm = _flat((205, 125, 80))
    cool = _flat((80, 140, 205))

    baker = UvBaker(mesh, layout, 96)
    baker.add(views[0], renders[0], warm)
    blocked = np.zeros((96, 96), dtype=bool)
    newly = baker.add(
        views[1], renders[1], cool, uv_mask=blocked, harmonize=True
    )

    assert newly == 0
    assert np.all(baker.dominant_view_map() <= 0)
