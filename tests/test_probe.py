"""Offline tests for :mod:`spz_tex.probe`.

The probe is a behavioural check, so these fakes stand in for the two server
personalities that matter: one that applies ControlNet and one that accepts the
payload and ignores it (a silent no-op, whatever the cause).  No network is
used.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from spz_tex import probe
from spz_tex.a1111 import A1111Error
from spz_tex.types import GenerationRequest, GenerationResult

PROBE_SIZE = 192


def _solid(value: int) -> Image.Image:
    return Image.new("RGB", (64, 64), (value, value, value))


class InertClient:
    """Accepts every ControlNet payload and returns the same image regardless.

    This mirrors a server that silently ignores units: HTTP 200, ``info``
    looks normal, and the conditioning image has no influence whatsoever.
    """

    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        return GenerationResult(images=[_solid(90)], seed=req.seed, info={}, label=req.label)


class SensitiveClient:
    """Changes the output whenever the control image changes.

    Uses the top-left pixel of the control image, which is 0 in the probe's
    gradient and 255 in its inverse.  The gradient's *mean* is identical for
    both images, so a fake keyed on the mean would wrongly look inert.
    """

    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        assert req.controlnet_image is not None
        corner = int(np.asarray(req.controlnet_image.convert("L"))[0, 0])
        return GenerationResult(
            images=[_solid(corner)], seed=req.seed, info={}, label=req.label
        )


class ExplodingClient:
    def generate(self, req: GenerationRequest) -> GenerationResult:
        raise RuntimeError("backend exploded")


class OfflineClient:
    def generate(self, req: GenerationRequest) -> GenerationResult:
        raise A1111Error("Could not connect to Stable Diffusion WebUI")


@pytest.fixture(autouse=True)
def _fresh_cache():
    probe.clear_cache()
    yield
    probe.clear_cache()


def test_inert_server_reports_inactive():
    client = InertClient()
    result = probe.controlnet_active(client)

    assert result.active is False
    assert result.cached is False
    assert result.seconds >= 0.0
    assert "no effect" in result.reason
    assert len(client.requests) == 2


def test_responsive_server_reports_active():
    client = SensitiveClient()
    result = probe.controlnet_active(client)

    assert result.active is True
    assert result.cached is False
    assert "changed the output" in result.reason


def test_probe_generations_differ_only_in_the_control_image():
    client = SensitiveClient()
    probe.controlnet_active(client, model="depth_model", seed=99)

    first, second = client.requests
    assert first.seed == second.seed == 99
    assert first.width == second.width == PROBE_SIZE
    assert first.height == second.height == PROBE_SIZE
    assert first.steps == second.steps
    assert first.cfg_scale == second.cfg_scale
    assert first.prompt == second.prompt
    assert first.controlnet_model == second.controlnet_model == "depth_model"
    assert first.controlnet_weight == second.controlnet_weight == 1.0
    np.testing.assert_array_equal(
        np.asarray(first.controlnet_image), 255 - np.asarray(second.controlnet_image)
    )
    # The ramp is a smooth vertical gradient covering 0..255.
    ramp = np.asarray(first.controlnet_image)
    assert int(ramp[0, :].min()) == 0 and int(ramp[-1, :].max()) == 255
    assert int(ramp[:, 0].min()) == 0 and int(ramp[:, 0].max()) == 255


def test_result_is_cached_per_server_and_model():
    client = SensitiveClient()
    first = probe.controlnet_active(client, model="depth_a")
    calls_after_first = len(client.requests)
    second = probe.controlnet_active(client, model="depth_a")

    assert first.cached is False
    assert second.cached is True
    assert second.active is first.active
    assert len(client.requests) == calls_after_first == 2

    # A different model is a different cache entry and probes again.
    third = probe.controlnet_active(client, model="depth_b")
    assert third.cached is False
    assert len(client.requests) == 4


def test_clear_cache_forces_a_new_probe():
    client = SensitiveClient()
    probe.controlnet_active(client)
    probe.clear_cache()
    result = probe.controlnet_active(client)

    assert result.cached is False
    assert len(client.requests) == 4


@pytest.mark.parametrize("client", [ExplodingClient(), OfflineClient()])
def test_failures_never_raise(client):
    result = probe.controlnet_active(client)

    assert result.active is False
    assert result.cached is False
    assert result.reason.startswith("probe failed:")
    assert result.seconds >= 0.0
