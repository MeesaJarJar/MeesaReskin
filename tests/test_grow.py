"""Offline tests for sequential ("growth") texturing.

Every test uses the shared synthetic sphere and :class:`FakeClient`; no network
and no Stable Diffusion server are involved.
"""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest
from PIL import Image
from support import FakeClient, MaskAwareFakeClient, fake_art, sphere_arrays

from spz_tex.coverage import frame_view, plan_views
from spz_tex.geometry import build_uv_layout
from spz_tex.grow import (
    DEFAULT_DENOISE,
    GrowStep,
    build_grow_request,
    grow,
    view_hole_mask,
)
from spz_tex.project import UvBaker
from spz_tex.renderer import render_view
from spz_tex.types import GenerationRequest, MeshData

#: Small enough to keep the suite fast, large enough that views overlap and
#: leave real holes.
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
    """A single-sided quad facing +Z; every visible texel has facing weight 1."""
    vertices = np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (4, 1))
    return MeshData(
        vertices=vertices, faces=faces, uvs=uvs, normals=normals, name="plane"
    )


class _UniformSubjectClient(FakeClient):
    """Returns a uniform, definitely-subject image (no backdrop rejection)."""

    def generate(self, req: GenerationRequest):
        self.requests.append(req)
        from spz_tex.types import GenerationResult

        return GenerationResult(
            images=[Image.new("RGB", (req.width, req.height), (180, 120, 60))],
            seed=req.seed,
            info={},
            label=req.label,
        )


def _base_request() -> GenerationRequest:
    return GenerationRequest(
        prompt="weathered green enamel with rust",
        negative_prompt="blurry, seam",
        steps=4,
        cfg_scale=5.0,
        seed=20261125,
        width=RES,
        height=RES,
    )


def _run(views, *, denoise: float = DEFAULT_DENOISE, atlas: int = ATLAS):
    mesh = _sphere()
    baker, steps = grow(
        mesh,
        build_uv_layout(mesh),
        FakeClient(),
        _base_request(),
        views,
        denoise=denoise,
        res=RES,
        atlas=atlas,
    )
    return mesh, baker, steps


def _coverage(mesh: MeshData, views) -> float:
    baker, _steps = grow(
        mesh,
        build_uv_layout(mesh),
        FakeClient(),
        _base_request(),
        views,
        res=RES,
        atlas=ATLAS,
    )
    return baker.coverage()


def _requests_by_step(steps, client: FakeClient) -> dict[int, GenerationRequest]:
    """Pair each non-skip step with the request it produced."""
    requests = iter(client.requests)
    mapping: dict[int, GenerationRequest] = {}
    for step in steps:
        if step.mode == "skip":
            continue
        mapping[step.index] = next(requests)
    assert next(requests, None) is None
    return mapping


@pytest.fixture(scope="module")
def sphere() -> MeshData:
    return _sphere()


@pytest.fixture(scope="module")
def layout(sphere: MeshData):
    return build_uv_layout(sphere)


@pytest.fixture(scope="module")
def planned(sphere: MeshData):
    return plan_views(sphere, n_views=6, width=RES, height=RES)


# ---------------------------------------------------------------------------
# Mode schedule
# ---------------------------------------------------------------------------


def test_first_view_is_seed_and_later_views_grow(sphere, layout, planned):
    client = FakeClient()
    _baker, steps = grow(
        sphere,
        layout,
        client,
        _base_request(),
        planned,
        res=RES,
        atlas=ATLAS,
    )

    assert len(steps) == len(planned)
    assert [step.index for step in steps] == list(range(1, len(planned) + 1))
    assert steps[0].mode == "seed"
    assert all(isinstance(step, GrowStep) for step in steps)
    assert all(isinstance(step.view, type(planned[0])) for step in steps)

    # The seed is a plain txt2img request: no init image, no inpainting mask.
    seed_request = client.requests[0]
    assert seed_request.init_image is None
    assert seed_request.mask is None
    assert seed_request.denoising_strength == pytest.approx(1.0)
    assert seed_request.controlnet_image is not None

    grow_steps = [step for step in steps if step.mode == "grow"]
    assert grow_steps, "later views must continue the atlas with img2img"
    by_step = _requests_by_step(steps, client)
    for step in grow_steps:
        request = by_step[step.index]
        assert request.init_image is not None
        assert request.mask is not None
        assert request.denoising_strength == pytest.approx(DEFAULT_DENOISE)
        assert 0.0 < step.visible_gap < 1.0

    # Every request consumed exactly one non-skip step.
    assert len(client.requests) == sum(1 for s in steps if s.mode != "skip")


# ---------------------------------------------------------------------------
# Skips
# ---------------------------------------------------------------------------


def test_view_with_nothing_new_is_skipped():
    # A head-on plane has no grazing silhouette, so one uniform-subject seed
    # writes every visible texel.  Viewing it a second time therefore has
    # literally nothing left to fill.
    plane = _plane()
    layout = build_uv_layout(plane)
    view = frame_view(plane, (0, 0, 5), width=RES, height=RES)
    repeated = [view, copy.deepcopy(view)]

    client = _UniformSubjectClient()
    baker, steps = grow(
        plane,
        layout,
        client,
        _base_request(),
        repeated,
        res=RES,
        atlas=ATLAS,
    )

    assert steps[0].mode == "seed"
    assert steps[1].mode == "skip"
    assert steps[1].visible_gap == pytest.approx(0.0)
    # Nothing new was generated for the duplicate view.
    assert len(client.requests) == 1

    # Repeating a view cannot lose coverage: the atlas is identical to a run
    # whose schedule stops after that view.
    single, _ = grow(
        plane,
        layout,
        _UniformSubjectClient(),
        _base_request(),
        repeated[:1],
        res=RES,
        atlas=ATLAS,
    )
    assert baker.coverage() == pytest.approx(single.coverage())
    assert baker.coverage() == pytest.approx(1.0)


def test_coverage_never_decreases_across_prefixes(sphere, layout, planned):
    coverages = []
    for count in range(1, len(planned) + 1):
        coverages.append(_coverage(sphere, planned[:count]))

    assert coverages[-1] > coverages[0]
    for earlier, later in itertools.pairwise(coverages):
        assert later >= earlier - 1e-12


# ---------------------------------------------------------------------------
# The mask handed to the backend
# ---------------------------------------------------------------------------


def test_client_mask_is_nontrivial_and_inside_coverage(sphere, layout, planned):
    client = FakeClient()
    _baker, steps = grow(
        sphere,
        layout,
        client,
        _base_request(),
        planned,
        res=RES,
        atlas=ATLAS,
    )
    by_step = _requests_by_step(steps, client)
    grow_steps = [step for step in steps if step.mode == "grow"]
    assert grow_steps

    for step in grow_steps:
        request = by_step[step.index]
        mask = np.asarray(request.mask.convert("L")) > 0
        render = render_view(sphere, step.view)
        covered = np.asarray(render.covered, dtype=bool)

        # Neither all black (no-op) nor all white (nothing built yet).
        assert mask.any()
        assert not mask.all()

        # The white region is strictly inside the visible silhouette.
        assert not np.any(mask & ~covered)
        assert int(np.count_nonzero(mask)) < int(np.count_nonzero(covered))

        # A non-black init image that is the textured render, not conditioning.
        init = np.asarray(request.init_image.convert("RGB"))
        assert init.shape[:2] == covered.shape
        assert int(init.max()) > 8
        assert request.controlnet_image is not None
        assert request.controlnet_image.size == (RES, RES)


def test_mask_aware_client_keeps_init_outside_the_grow_mask(sphere, layout, planned):
    client = MaskAwareFakeClient()
    _baker, steps = grow(
        sphere,
        layout,
        client,
        _base_request(),
        planned,
        res=RES,
        atlas=ATLAS,
    )
    by_step = _requests_by_step(steps, client)
    grow_steps = [step for step in steps if step.mode == "grow"]
    assert grow_steps

    for step in grow_steps:
        request = by_step[step.index]
        image = client.generate(request).images[0]
        mask = np.asarray(request.mask.convert("L")) > 127
        init = np.asarray(request.init_image.convert("RGB"))
        output = np.asarray(image.convert("RGB"))
        np.testing.assert_array_equal(output[~mask], init[~mask])
        assert not np.array_equal(output[mask], init[mask])


def test_view_hole_mask_is_exact_and_degenerate_at_the_ends(sphere, layout, planned):
    fresh = UvBaker(sphere, layout, ATLAS)
    view = planned[0]
    render = render_view(sphere, view)

    # With nothing painted, nearly every visible pixel is a hole.  The thin
    # grazing silhouette band cannot be written by any projection (facing
    # weight 0), so it is legitimately absent even on an empty atlas.
    empty_atlas_mask = np.asarray(view_hole_mask(fresh, view, render)) > 0
    covered = np.asarray(render.covered, dtype=bool)
    assert not np.any(empty_atlas_mask & ~covered)
    assert empty_atlas_mask.sum() / covered.sum() > 0.8

    # After baking this view with an image that is all subject, the same
    # camera has almost nothing left to fill: only the low-confidence grazing
    # fringe remains (its weight is below the confidence threshold).
    fresh.add(view, render, Image.new("RGB", (RES, RES), (180, 120, 60)))
    filled_mask = np.asarray(view_hole_mask(fresh, view, render)) > 0
    remaining = filled_mask.sum() / covered.sum()
    assert remaining < 0.1
    assert remaining < 0.25 * (empty_atlas_mask.sum() / covered.sum())

    # A different camera still sees genuine holes, but not only holes.
    other = render_view(sphere, planned[1])
    partial = np.asarray(view_hole_mask(fresh, planned[1], other)) > 0
    other_covered = np.asarray(other.covered, dtype=bool)
    assert not np.any(partial & ~other_covered)
    fraction = partial.sum() / other_covered.sum()
    assert 0.0 < fraction < 1.0


# ---------------------------------------------------------------------------
# Request builder invariants
# ---------------------------------------------------------------------------


def test_build_grow_request_sets_img2img_fields(sphere, planned):
    view = planned[0]
    render = render_view(sphere, view)
    current = fake_art("current", size=RES)
    hole_mask = np.zeros((RES, RES), dtype=bool)
    hole_mask[20:70, 30:90] = True

    base = _base_request()
    request = build_grow_request(view, render, current, hole_mask, base, denoise=0.55)

    assert request is not base
    assert request.prompt == base.prompt
    assert request.seed == base.seed
    assert request.width == RES and request.height == RES
    assert request.denoising_strength == pytest.approx(0.55)
    assert request.init_image is not None
    assert request.init_image.size == (RES, RES)
    assert request.mask is not None
    assert request.mask.size == (RES, RES)
    assert request.controlnet_image is not None
    assert request.controlnet_image.size == (RES, RES)


def test_build_grow_request_rejects_degenerate_inputs(sphere, planned):
    view = planned[0]
    render = render_view(sphere, view)
    current = fake_art("current", size=RES)
    base = _base_request()

    empty = np.zeros((RES, RES), dtype=bool)
    full = np.ones((RES, RES), dtype=bool)
    block = np.zeros((RES, RES), dtype=bool)
    block[10:40, 10:40] = True

    with pytest.raises(ValueError):
        build_grow_request(view, render, current, empty, base)

    with pytest.raises(ValueError):
        build_grow_request(view, render, current, full, base)

    with pytest.raises(ValueError):
        build_grow_request(
            view,
            render,
            Image.new("RGB", (RES, RES), (0, 0, 0)),
            block,
            base,
        )

    with pytest.raises(ValueError):
        build_grow_request(view, render, current, block, base, denoise=0.0)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_growth_is_deterministic(sphere, layout, planned):
    first_client = FakeClient()
    second_client = FakeClient()
    first, first_steps = grow(
        sphere,
        layout,
        first_client,
        _base_request(),
        planned,
        res=RES,
        atlas=ATLAS,
    )
    second, second_steps = grow(
        sphere,
        layout,
        second_client,
        _base_request(),
        planned,
        res=RES,
        atlas=ATLAS,
    )

    atlas_a = np.asarray(first.result(background=(28, 28, 28), dilate_px=0))
    atlas_b = np.asarray(second.result(background=(28, 28, 28), dilate_px=0))
    np.testing.assert_array_equal(atlas_a, atlas_b)

    assert [step.mode for step in first_steps] == [step.mode for step in second_steps]
    for a, b in zip(first_steps, second_steps, strict=True):
        assert a.visible_gap == pytest.approx(b.visible_gap)
        assert a.seam_before == pytest.approx(b.seam_before) or (
            a.seam_before is None and b.seam_before is None
        )

    assert len(first_client.requests) == len(second_client.requests)
    for a, b in zip(first_client.requests, second_client.requests, strict=True):
        assert a.label == b.label
        if a.mask is None:
            assert b.mask is None
        else:
            np.testing.assert_array_equal(np.asarray(a.mask), np.asarray(b.mask))
        if a.init_image is not None:
            np.testing.assert_array_equal(
                np.asarray(a.init_image), np.asarray(b.init_image)
            )
