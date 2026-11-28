"""Tests for the honest post-composite mask path of the ``spz_ctl`` service.

The service has no latent inpainting: it samples the whole frame and composites
the result through the feathered mask.  These tests pin that rule (and the 422
when a mask arrives without an init image) without torch, diffusers or a GPU.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import threading
import types

import numpy as np
import pytest
from PIL import Image

from spz_ctl.mask import composite_through_mask, masked_result
from spz_ctl.protocol import build_info, parse_request, resolve_seed

RES = 64


def _b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _mask() -> Image.Image:
    mask = Image.new("L", (RES, RES), 0)
    mask.paste(255, (24, 20, 44, 48))
    return mask


def _plain(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (RES, RES), color)


# ---------------------------------------------------------------------------
# The compositing rule
# ---------------------------------------------------------------------------


def test_masked_composite_preserves_init_far_outside_the_mask():
    init = _plain((20, 40, 200))
    generated = _plain((230, 60, 30))
    out = np.asarray(
        composite_through_mask(generated, init, _mask(), feather=2)
    )

    # Far from the mask the init wins exactly (no drift, no feather bleed).
    np.testing.assert_array_equal(out[0:10, 0:10], np.asarray(init)[0:10, 0:10])
    np.testing.assert_array_equal(
        out[RES - 8 :, RES - 8 :], np.asarray(init)[RES - 8 :, RES - 8 :]
    )
    # Deep inside the mask the generated pixels win exactly.
    np.testing.assert_array_equal(
        out[33:37, 33:37], np.asarray(generated)[33:37, 33:37]
    )


def test_mask_edge_is_feathered_not_hard():
    init = _plain((20, 40, 200))
    generated = _plain((230, 60, 30))
    padded = Image.new("L", (RES, RES), 0)
    padded.paste(255, (24, 24, 40, 40))

    hard = np.asarray(
        composite_through_mask(generated, init, padded, feather=0)
    )
    soft = np.asarray(
        composite_through_mask(generated, init, padded, feather=4)
    )

    # One pixel outside the hard mask: a hard composite keeps init, a feathered
    # one has already started blending toward the generated colour.
    assert np.array_equal(hard[24, 22], np.asarray(init)[24, 22])
    assert not np.array_equal(soft[24, 22], np.asarray(init)[24, 22])
    assert not np.array_equal(soft[24, 22], np.asarray(generated)[24, 22])


def test_mask_invert_swaps_the_generated_region():
    init = _plain((10, 10, 10))
    generated = _plain((240, 240, 240))
    out = np.asarray(
        composite_through_mask(
            generated, init, _mask(), feather=0, invert=True
        )
    )
    # Inverted: the rectangle is now the preserved region, not the repaint.
    np.testing.assert_array_equal(out[30, 30], np.asarray(init)[30, 30])
    np.testing.assert_array_equal(out[5, 5], np.asarray(generated)[5, 5])


def test_unmasked_request_is_returned_unchanged():
    spec = parse_request(
        {
            "prompt": "x",
            "init_images": [_b64(_plain((1, 2, 3)))],
            "denoising_strength": 0.4,
        },
        mode="img2img",
    )
    generated = _plain((200, 100, 50))
    out, composited = masked_result(spec, generated, _plain((1, 2, 3)))
    assert composited is False
    assert out is generated


def test_masked_request_composites_through_the_spec():
    mask = _mask()
    spec = parse_request(
        {
            "prompt": "x",
            "init_images": [_b64(_plain((0, 0, 255)))],
            "mask": _b64(mask),
            "mask_blur": 0,
            "denoising_strength": 0.4,
        },
        mode="img2img",
    )
    generated = _plain((255, 0, 0))
    out, composited = masked_result(spec, generated, _plain((0, 0, 255)))
    assert composited is True
    pixels = np.asarray(out)
    np.testing.assert_array_equal(pixels[0, 0], [0, 0, 255])
    np.testing.assert_array_equal(pixels[30, 30], [255, 0, 0])


def test_masked_result_without_init_is_refused():
    spec = parse_request(
        {
            "prompt": "x",
            "init_images": [_b64(_plain((0, 0, 0)))],
            "mask": _b64(_mask()),
        },
        mode="img2img",
    )
    # Build the impossible state by hand: parse_request already rejects the
    # wire shape, so this only protects direct callers.
    broken = dataclasses.replace(spec, init_image=None)
    with pytest.raises(ValueError, match="init"):
        masked_result(broken, _plain((1, 1, 1)), None)


# ---------------------------------------------------------------------------
# HTTP surface: 422 for mask without init, and the info line
# ---------------------------------------------------------------------------

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from spz_ctl.app import create_app


class _FakeEngine:
    """Routes-only fake: returns the init image, plus honest info."""

    device = "cpu"
    dtype_name = "fp32"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.specs = []

    @property
    def inference_lock(self) -> threading.Lock:
        return self._lock

    def generate(self, spec):
        self.specs.append(spec)
        seed = resolve_seed(spec.seed)
        return types.SimpleNamespace(
            images=[b"\x89PNGfake"],
            seed=seed,
            info=build_info(spec, seed),
            elapsed_s=0.01,
            applied=None,
        )


@pytest.fixture
def client(tmp_path):
    checkpoint = tmp_path / "fake.safetensors"
    checkpoint.write_bytes(b"not weights")
    app = create_app(
        _FakeEngine(),
        checkpoint_path=checkpoint,
        controlnet_name="control_v11f1p_sd15_depth",
    )
    return TestClient(app)


def test_mask_without_init_images_returns_422(client):
    response = client.post(
        "/sdapi/v1/img2img",
        json={"prompt": "x", "mask": _b64(_mask())},
    )
    assert response.status_code == 422
    assert "init_images" in response.json()["detail"]


def test_masked_route_reports_post_composite_info(client):
    response = client.post(
        "/sdapi/v1/img2img",
        json={
            "prompt": "x",
            "init_images": [_b64(_plain((5, 5, 5)))],
            "mask": _b64(_mask()),
            "denoising_strength": 0.35,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    info = json.loads(payload["info"])
    assert (
        info["extra_generation_params"]["Inpaint area"]
        == "post-composite (approximate)"
    )
