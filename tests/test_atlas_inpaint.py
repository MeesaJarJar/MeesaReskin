"""Offline tests for atlas-space inpainting.

Every test runs against synthetic atlases, a real :class:`UvBaker` on a small
sphere/plane, or a tiny stand-in baker.  Nothing touches the network.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from support import fake_art, sphere_arrays

from spz_tex.atlas_inpaint import (
    AtlasInpaintReport,
    build_atlas_mask,
    inpaint_atlas,
)
from spz_tex.coverage import frame_view
from spz_tex.geometry import build_uv_layout
from spz_tex.project import UvBaker
from spz_tex.renderer import render_view
from spz_tex.types import GenerationRequest, GenerationResult, MeshData

#: Small enough to keep the suite fast, large enough to tile.
ATLAS = 128


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sphere(n_lat: int = 10, n_lon: int = 20) -> MeshData:
    vertices, faces, uvs = sphere_arrays(n_lat=n_lat, n_lon=n_lon)
    normals = vertices / np.maximum(
        np.linalg.norm(vertices, axis=1, keepdims=True), 1e-12
    )
    return MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs.astype(np.float32),
        normals=normals.astype(np.float32),
        name="sphere",
    )


def _plane() -> MeshData:
    vertices = np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (4, 1))
    return MeshData(
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        normals=normals,
        name="plane",
    )


class _StubBaker:
    """Minimal baker surface read by :func:`build_atlas_mask`."""

    def __init__(self, weight, covered=None, dominant=None) -> None:
        self._weight = np.asarray(weight, dtype=np.float32)
        self._covered = (
            np.ones(self._weight.shape, dtype=bool)
            if covered is None
            else np.asarray(covered, dtype=bool)
        )
        self._dominant = (
            np.zeros(self._weight.shape, dtype=np.int16)
            if dominant is None
            else np.asarray(dominant, dtype=np.int16)
        )

    def weight_map(self) -> np.ndarray:
        return self._weight.copy()

    def uv_covered_mask(self) -> np.ndarray:
        return self._covered.copy()

    def dominant_view_map(self) -> np.ndarray:
        return self._dominant.copy()


class _FlatClient:
    """Returns one flat colour for every tile and records the requests."""

    def __init__(self, colour: tuple[int, int, int]) -> None:
        self.colour = colour
        self.requests: list[GenerationRequest] = []

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        return GenerationResult(
            images=[Image.new("RGB", (req.width, req.height), self.colour)],
            seed=req.seed,
            info={},
            label=req.label,
        )


class _LabelColourClient(_FlatClient):
    """Picks a colour from the tile index in ``req.label``.

    ``inpaint_atlas`` labels tiles ``atlas_tile_NNN`` in a deterministic
    row-major grid order, so this lets a test give adjacent tiles deliberately
    different flat colours without depending on call order.
    """

    def __init__(self, colours: list[tuple[int, int, int]]) -> None:
        super().__init__(colours[0])
        self.colours = colours

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        index = int(str(req.label).rsplit("_", 1)[-1])
        colour = self.colours[index % len(self.colours)]
        return GenerationResult(
            images=[Image.new("RGB", (req.width, req.height), colour)],
            seed=req.seed,
            info={},
            label=req.label,
        )


class _BoomClient:
    def generate(self, req: GenerationRequest) -> GenerationResult:  # pragma: no cover
        raise ValueError("gpu on fire")


def _ring_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    mask[4:-4, 4:-4] = True
    return mask


@pytest.fixture(scope="module")
def sphere() -> MeshData:
    return _sphere()


@pytest.fixture(scope="module")
def layout(sphere: MeshData):
    return build_uv_layout(sphere)


# ---------------------------------------------------------------------------
# build_atlas_mask
# ---------------------------------------------------------------------------


def test_build_atlas_mask_fresh_baker_masks_the_footprint(sphere, layout):
    baker = UvBaker(sphere, layout, ATLAS)
    covered = baker.uv_covered_mask()

    mask = build_atlas_mask(baker)

    assert isinstance(mask, np.ndarray)
    assert mask.shape == (ATLAS, ATLAS)
    assert mask.dtype == np.bool_
    # A fresh baker has nothing written, so every covered texel is a hole.
    assert covered.mean() > 0.9
    assert np.all(mask[covered])
    assert mask.mean() > 0.9


def test_build_atlas_mask_fully_covered_atlas_is_clean():
    plane = _plane()
    layout = build_uv_layout(plane)
    view = frame_view(plane, (0, 0, 5), width=64, height=64)
    render = render_view(plane, view)
    # The island rim sits on the silhouette where a render is not "covered";
    # this test is about mask policy, so give the baker a full G-buffer.
    render.covered[:] = True
    baker = UvBaker(plane, layout, 64, depth_tolerance=10.0)
    baker.add(view, render, fake_art("plane", size=64))
    assert baker.coverage() == pytest.approx(1.0)

    mask = build_atlas_mask(baker)

    # Every covered texel is written with a comparable weight and one view
    # dominates everywhere: no empty, no low confidence, no seam band.
    assert int(np.count_nonzero(mask)) == 0


def test_include_seams_controls_the_dominance_band():
    weight = np.ones((32, 32), dtype=np.float32)
    dominant = np.zeros((32, 32), dtype=np.int16)
    dominant[:, 16:] = 1
    baker = _StubBaker(weight, dominant=dominant)

    without = build_atlas_mask(baker, include_seams=False, dilate_px=0)
    with_seams = build_atlas_mask(baker, include_seams=True, seam_band_px=2, dilate_px=0)

    assert int(np.count_nonzero(without)) == 0
    assert with_seams.any()
    # A band, not the whole atlas.
    assert with_seams.sum() < weight.size
    # The band hugs the boundary between columns 15 and 16.
    columns = np.nonzero(with_seams.any(axis=0))[0]
    assert columns.min() == 16 - 2 - 1
    assert columns.max() == 16 + 2


def test_dilation_grows_the_mask_monotonically():
    weight = np.ones((40, 40), dtype=np.float32)
    weight[10:20, 10:20] = 0.0
    baker = _StubBaker(weight)

    small = build_atlas_mask(baker, include_seams=False, dilate_px=0)
    large = build_atlas_mask(baker, include_seams=False, dilate_px=4)

    assert small.any()
    assert large.sum() > small.sum()
    # Growth only adds texels: the small mask is a strict subset.
    assert np.all(large[small])
    assert int(np.count_nonzero(large[~small])) > 0


def test_mask_is_clamped_to_the_painted_footprint():
    weight = np.zeros((64, 64), dtype=np.float32)
    covered = np.zeros((64, 64), dtype=bool)
    covered[20:40, 20:40] = True
    baker = _StubBaker(weight, covered=covered, dominant=np.full((64, 64), -1))

    mask = build_atlas_mask(baker, include_seams=False, dilate_px=6)

    assert mask[30, 30]
    ys, xs = np.nonzero(mask)
    # 6 px of dilation around [20, 40) can reach [14, 46), never further.
    assert ys.min() >= 14 and ys.max() <= 45
    assert xs.min() >= 14 and xs.max() <= 45


# ---------------------------------------------------------------------------
# inpaint_atlas
# ---------------------------------------------------------------------------


def test_inpaint_fills_only_the_hole():
    atlas_array = np.full((128, 128, 3), (90, 100, 110), dtype=np.uint8)
    atlas_array[50:80, 50:80] = 0
    atlas = Image.fromarray(atlas_array, "RGB")

    mask = np.zeros((128, 128), dtype=bool)
    mask[50:80, 50:80] = True

    client = _FlatClient((250, 10, 30))
    out, report = inpaint_atlas(atlas, mask, client, prompt="oak barrel", tile=128)

    assert isinstance(out, Image.Image)
    assert isinstance(report, AtlasInpaintReport)
    result = np.asarray(out).astype(np.int16)
    original = np.asarray(atlas).astype(np.int16)

    # Outside the mask: byte-identical.
    np.testing.assert_array_equal(result[~mask], original[~mask])
    # Inside the mask: exactly the colour the backend returned.
    np.testing.assert_array_equal(
        result[mask], np.tile(np.array([250, 10, 30]), (int(mask.sum()), 1))
    )

    assert report.tiles == 1
    assert len(client.requests) == 1
    assert report.masked_fraction == pytest.approx(float(mask.mean()))
    assert report.filled_fraction == pytest.approx(float(mask.mean()))
    assert report.seconds >= 0.0

    request = client.requests[0]
    assert request.init_image is not None
    assert request.controlnet_image is None
    assert request.controlnet_model is None
    assert request.denoising_strength == pytest.approx(0.9)
    assert request.prompt == "oak barrel"
    assert request.seed == 0
    # The request mask includes the dilated context ring, so it has both
    # colours; it is never all white.
    request_mask = np.asarray(request.mask)
    assert request_mask.max() == 255
    assert request_mask.min() == 0


def test_tile_overlap_leaves_no_visible_seam():
    atlas = Image.new("RGB", (160, 64), (70, 70, 70))
    mask = np.ones((64, 160), dtype=bool)

    client = _LabelColourClient([(70, 70, 70), (130, 130, 130)])
    out, report = inpaint_atlas(
        atlas, mask, client, prompt="oak", tile=96, overlap=32
    )

    assert report.tiles == 2 == len(client.requests)
    result = np.asarray(out).astype(np.int16)

    # The two tiles are deliberately different flat colours.  A hard composite
    # would produce an 60/255 step at the tile border; the feather must keep
    # every adjacent pair below 3/255.
    horizontal = np.abs(result[:, 1:, :] - result[:, :-1, :]).max()
    vertical = np.abs(result[1:, :, :] - result[:-1, :, :]).max()
    assert horizontal < 3
    assert vertical < 3
    # Both ends really are the two different colours (the tiles were used).
    assert tuple(result[0, 0]) == (70, 70, 70)
    assert tuple(result[0, -1]) == (130, 130, 130)


def test_empty_tiles_are_skipped():
    atlas = Image.new("RGB", (256, 256), (80, 80, 80))
    mask = np.zeros((256, 256), dtype=bool)
    mask[0:30, 0:30] = True

    client = _FlatClient((200, 100, 50))
    out, report = inpaint_atlas(
        atlas, mask, client, prompt="oak", tile=64, overlap=16
    )

    # 5x5 = 25 candidate windows at this geometry; only the top-left one sees
    # the (dilated) hole.
    assert report.tiles == 1
    assert len(client.requests) == 1
    assert report.tiles < 25
    assert tuple(np.asarray(out)[0, 0]) == (200, 100, 50)


def test_inpaint_is_deterministic_and_reports_counters():
    rng = np.random.default_rng(1234)
    atlas = Image.fromarray(
        rng.integers(60, 200, size=(96, 96, 3), dtype=np.uint8), "RGB"
    )
    mask = np.zeros((96, 96), dtype=bool)
    mask[20:70, 25:75] = True

    first_client = _FlatClient((200, 30, 40))
    second_client = _FlatClient((200, 30, 40))
    first, first_report = inpaint_atlas(
        atlas, mask, first_client, prompt="weathered oak", tile=64, overlap=16
    )
    second, second_report = inpaint_atlas(
        atlas, mask, second_client, prompt="weathered oak", tile=64, overlap=16
    )

    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    assert first_report.tiles == second_report.tiles == len(first_client.requests)
    assert first_report.tiles == len(second_client.requests)
    assert first_report.masked_fraction == pytest.approx(float(mask.mean()))
    assert first_report.filled_fraction == pytest.approx(float(mask.mean()))
    assert first_report.seconds >= 0.0
    assert [req.label for req in first_client.requests] == [
        req.label for req in second_client.requests
    ]
    assert all(req.seed == 0 for req in first_client.requests)
    assert all(req.controlnet_image is None for req in first_client.requests)


def test_empty_mask_sends_nothing():
    atlas = Image.new("RGB", (64, 64), (10, 20, 30))
    client = _FlatClient((250, 250, 250))

    out, report = inpaint_atlas(
        atlas, np.zeros((64, 64), dtype=bool), client, prompt="oak"
    )

    np.testing.assert_array_equal(np.asarray(out), np.asarray(atlas))
    assert report.tiles == 0
    assert report.masked_fraction == 0.0
    assert report.filled_fraction == 0.0
    assert client.requests == []


def test_mask_shape_must_match_the_atlas():
    atlas = Image.new("RGB", (64, 64), (10, 20, 30))
    with pytest.raises(ValueError):
        inpaint_atlas(
            atlas, np.zeros((32, 32), dtype=bool), _FlatClient((0, 0, 0)), prompt="x"
        )


def test_backend_failure_names_the_tile():
    atlas = Image.new("RGB", (128, 128), (10, 20, 30))
    mask = _ring_mask(128)

    with pytest.raises(RuntimeError, match=r"tile 0 .*gpu on fire"):
        inpaint_atlas(atlas, mask, _BoomClient(), prompt="x", tile=64)
