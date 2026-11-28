"""Offline tests for the iterative refine loop.

Every test runs against a synthetic mesh and the shared :class:`FakeClient`;
no network, no Stable Diffusion server.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from support import FakeClient, MaskAwareFakeClient, fake_art, sphere_arrays

from spz_tex.coverage import frame_view, plan_views
from spz_tex.geometry import build_uv_layout
from spz_tex.project import UvBaker
from spz_tex.refine import (
    GapReport,
    RefinePass,
    _gap_mask,
    _visible_fraction,
    find_gaps,
    make_inpaint_request,
    plan_gap_view,
    refine,
)
from spz_tex.renderer import render_view
from spz_tex.types import GenerationRequest, GenerationResult, MeshData

#: Small enough to keep the suite fast, large enough that the atlas has holes.
ATLAS = 256
RES = 128


# ---------------------------------------------------------------------------
# Fixtures / helpers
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


def _views(mesh: MeshData, count: int = 6) -> list:
    return plan_views(mesh, n_views=count, width=RES, height=RES)


def _bake(baker: UvBaker, mesh: MeshData, view, label: str) -> int:
    render = render_view(mesh, view)
    return baker.add(view, render, fake_art(label))


class _SameArtClient:
    """Returns an identical image every pass, and never adds any subject.

    The normals backdrop colour is recognised by
    :func:`spz_tex.artmask.art_subject_mask`, so every pass is rejected and
    the loop must notice that two consecutive passes gained nothing.
    """

    def __init__(self, size: int = RES) -> None:
        self.requests: list[GenerationRequest] = []
        self.size = size

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        return GenerationResult(
            images=[Image.new("RGB", (self.size, self.size), (128, 128, 255))],
            seed=req.seed,
            info={},
            label=req.label,
        )


@pytest.fixture(scope="module")
def sphere() -> MeshData:
    return _sphere()


@pytest.fixture(scope="module")
def layout(sphere: MeshData):
    return build_uv_layout(sphere)


@pytest.fixture(scope="module")
def planned(sphere: MeshData):
    return _views(sphere)


# ---------------------------------------------------------------------------
# find_gaps
# ---------------------------------------------------------------------------


def test_find_gaps_fresh_baker_is_fully_empty(sphere, layout):
    baker = UvBaker(sphere, layout, ATLAS)
    report = find_gaps(baker)
    assert isinstance(report, GapReport)
    assert report.total_texels > 0
    assert report.empty_fraction == pytest.approx(1.0)
    assert report.low_confidence_fraction == pytest.approx(0.0)


def test_find_gaps_shrinks_after_views(sphere, layout, planned):
    one = UvBaker(sphere, layout, ATLAS)
    _bake(one, sphere, planned[0], "one")
    after_one = find_gaps(one)
    assert 0.0 < after_one.empty_fraction < 1.0
    assert after_one.total_texels == find_gaps(UvBaker(sphere, layout, ATLAS)).total_texels

    full = UvBaker(sphere, layout, ATLAS)
    for index, view in enumerate(planned, 1):
        _bake(full, sphere, view, f"full{index}")
    after_sweep = find_gaps(full)
    assert after_sweep.empty_fraction < after_one.empty_fraction
    assert after_sweep.empty_fraction < 0.01
    # A full sweep leaves a real atlas behind: the scalar coverage agrees.
    assert full.coverage() > 0.99


# ---------------------------------------------------------------------------
# plan_gap_view
# ---------------------------------------------------------------------------


def test_plan_gap_view_returns_none_on_fully_covered_atlas():
    plane = _plane()
    layout = build_uv_layout(plane)
    view = frame_view(plane, (0, 0, 5), width=64, height=64)
    render = render_view(plane, view)
    # The outer ring of a UV island sits exactly on the mesh silhouette, where
    # a normal render is not "covered".  Treat every pixel as covered and give
    # the depth test a lot of slack so this test is about coverage, not
    # silhouette precision.
    render.covered[:] = True
    baker = UvBaker(plane, layout, 64, depth_tolerance=10.0)
    baker.add(view, render, fake_art("plane"))
    assert baker.coverage() == pytest.approx(1.0)

    assert find_gaps(baker).empty_fraction == pytest.approx(0.0)
    assert plan_gap_view(baker, plane, layout, res=64) is None


def test_plan_gap_view_frames_a_visible_half(sphere, layout, planned):
    baker = UvBaker(sphere, layout, ATLAS)
    _bake(baker, sphere, planned[0], "half")
    assert baker.coverage() < 0.5

    gap_view = plan_gap_view(baker, sphere, layout, res=RES)
    assert gap_view is not None
    assert gap_view.width == RES and gap_view.height == RES

    # The returned camera must actually see the gap it was aimed at.
    render = render_view(sphere, gap_view)
    _indices, positions = baker.texel_positions(_gap_mask(baker))
    assert positions.shape[0] > 0
    assert _visible_fraction(gap_view, render, positions) > 0.02


# ---------------------------------------------------------------------------
# UvBaker additive capabilities
# ---------------------------------------------------------------------------


def test_add_uv_mask_writes_only_inside_mask(sphere, layout, planned):
    baker = UvBaker(sphere, layout, ATLAS)
    allowed = np.zeros((ATLAS, ATLAS), dtype=bool)
    allowed[:, : ATLAS // 2] = True

    newly = _bake_masked(baker, sphere, planned[0], "masked", allowed)
    assert newly > 0

    weight = baker.weight_map()
    assert weight.shape == (ATLAS, ATLAS)
    assert np.count_nonzero(weight[~allowed]) == 0
    assert np.count_nonzero(weight[allowed]) > 0

    # Composes with art_mask: a subject-free art mask removes everything the
    # uv mask would otherwise have allowed.
    strict = UvBaker(sphere, layout, ATLAS)
    render = render_view(sphere, planned[0])
    art = fake_art("masked")
    strict.add(
        planned[0],
        render,
        art,
        art_mask=np.zeros((art.height, art.width), dtype=bool),
        uv_mask=allowed,
    )
    assert np.count_nonzero(strict.weight_map()) == 0
    assert np.all(strict.dominant_view_map() == -1)


def _bake_masked(baker, mesh, view, label, uv_mask):
    render = render_view(mesh, view)
    return baker.add(view, render, fake_art(label), uv_mask=uv_mask)


def test_dominant_view_map_matches_strongest_contribution(sphere, layout, planned):
    first, second = planned[0], planned[1]
    both = UvBaker(sphere, layout, ATLAS)
    _bake(both, sphere, first, "dom_a")
    _bake(both, sphere, second, "dom_b")

    solo_first = UvBaker(sphere, layout, ATLAS)
    _bake(solo_first, sphere, first, "dom_a")
    solo_second = UvBaker(sphere, layout, ATLAS)
    _bake(solo_second, sphere, second, "dom_b")
    weight_first = solo_first.weight_map()
    weight_second = solo_second.weight_map()

    expected = np.where(weight_first >= weight_second, 0, 1).astype(np.int16)
    empty = both.weight_map() <= 0
    expected[empty] = -1

    dominant = both.dominant_view_map()
    assert dominant.shape == (ATLAS, ATLAS)
    assert dominant.dtype == np.int16
    np.testing.assert_array_equal(dominant, expected)
    assert np.all(dominant[empty] == -1)
    assert set(np.unique(dominant)) == {-1, 0, 1}


# ---------------------------------------------------------------------------
# make_inpaint_request
# ---------------------------------------------------------------------------


def test_make_inpaint_request_sets_img2img_fields(sphere, planned):
    view = planned[0]
    render = render_view(sphere, view)
    current = fake_art("current", size=RES)
    mask_array = np.zeros((RES, RES), dtype=np.uint8)
    mask_array[20:60, 30:70] = 255
    base = GenerationRequest(
        prompt="weathered oak", negative_prompt="blurry", seed=77, steps=4
    )

    request = make_inpaint_request(
        view, render, current, mask_array, base, denoise=0.6
    )

    assert request is not base
    assert request.prompt == "weathered oak"
    assert request.negative_prompt == "blurry"
    assert request.seed == 77
    assert request.width == RES and request.height == RES
    assert request.denoising_strength == pytest.approx(0.6)
    assert request.init_image is not None
    assert request.init_image.size == (RES, RES)
    assert request.controlnet_image is not None
    assert request.controlnet_image.size == (RES, RES)

    # The inpaint mask travels as an extra attribute (GenerationRequest has no
    # mask field); it must never be all black.
    mask = getattr(request, "mask", None)
    assert isinstance(mask, Image.Image)
    assert np.asarray(mask).max() == 255


def test_make_inpaint_request_replaces_black_init(sphere, planned):
    view = planned[0]
    render = render_view(sphere, view)
    black = Image.new("RGB", (RES, RES), (0, 0, 0))
    mask = np.zeros((RES, RES), dtype=bool)
    mask[10:30, 10:30] = True

    request = make_inpaint_request(
        view, render, black, mask, GenerationRequest(prompt="x")
    )
    assert request.init_image is not None
    assert int(np.asarray(request.init_image).max()) > 0


def test_make_inpaint_request_rejects_empty_mask(sphere, planned):
    view = planned[0]
    render = render_view(sphere, view)
    with pytest.raises(ValueError):
        make_inpaint_request(
            view,
            render,
            fake_art("current", size=RES),
            np.zeros((RES, RES), dtype=bool),
            GenerationRequest(prompt="x"),
        )


# ---------------------------------------------------------------------------
# refine loop
# ---------------------------------------------------------------------------


def test_refine_grows_coverage_monotonically(sphere, layout, planned):
    baker = UvBaker(sphere, layout, ATLAS)
    _bake(baker, sphere, planned[0], "base0")
    _bake(baker, sphere, planned[1], "base1")
    before = baker.coverage()

    client = FakeClient()
    base = GenerationRequest(prompt="oak barrel", seed=1234, steps=4, width=RES, height=RES)
    records = refine(baker, sphere, layout, client, base, passes=2, res=RES)

    assert len(records) == 2
    assert all(isinstance(record, RefinePass) for record in records)
    assert [record.index for record in records] == [1, 2]
    assert baker.coverage() > before
    assert records[1].gap.empty_fraction <= records[0].gap.empty_fraction
    assert all(record.gained_pixels > 0 for record in records)
    assert all(record.gained_fraction > 0.0 for record in records)
    assert all(record.seconds >= 0.0 for record in records)
    assert all(record.art.size == (96, 96) for record in records)

    assert len(client.requests) == 2
    for request in client.requests:
        assert request.init_image is not None
        assert request.controlnet_image is not None
        assert request.denoising_strength == pytest.approx(0.75)
        assert getattr(request, "mask", None) is not None


def test_mask_aware_client_keeps_init_outside_the_refine_mask(
    sphere, layout, planned
):
    baker = UvBaker(sphere, layout, ATLAS)
    _bake(baker, sphere, planned[0], "maskbase")
    client = MaskAwareFakeClient()
    base = GenerationRequest(
        prompt="oak barrel", seed=1234, steps=4, width=RES, height=RES
    )
    records = refine(baker, sphere, layout, client, base, passes=1, res=RES)

    assert len(records) == 1 == len(client.requests)
    request = client.requests[0]
    mask = np.asarray(request.mask.convert("L")) > 127
    init = np.asarray(request.init_image.convert("RGB"))
    art = np.asarray(records[0].art.convert("RGB"))
    np.testing.assert_array_equal(art[~mask], init[~mask])


def test_refine_is_resumable(sphere, layout, planned):
    baker = UvBaker(sphere, layout, ATLAS)
    _bake(baker, sphere, planned[0], "resume0")
    base = GenerationRequest(prompt="oak", seed=7, steps=2, width=RES, height=RES)

    first = refine(baker, sphere, layout, FakeClient(), base, passes=1, res=RES)
    assert [record.index for record in first] == [1]

    coverage = baker.coverage()
    second = refine(baker, sphere, layout, FakeClient(), base, passes=1, res=RES)
    assert [record.index for record in second] == [2]
    assert baker.coverage() > coverage


def test_refine_stops_early_when_art_adds_nothing(sphere, layout, planned):
    baker = UvBaker(sphere, layout, ATLAS)
    _bake(baker, sphere, planned[0], "early")
    before = baker.coverage()

    client = _SameArtClient()
    base = GenerationRequest(prompt="oak", seed=9, steps=2, width=RES, height=RES)
    records = refine(baker, sphere, layout, client, base, passes=6, res=RES)

    # Two no-gain passes in a row stop the loop long before six.
    assert len(records) == 2
    assert all(record.gained_fraction < 0.005 for record in records)
    assert all(record.gained_pixels == 0 for record in records)
    assert baker.coverage() == pytest.approx(before)
