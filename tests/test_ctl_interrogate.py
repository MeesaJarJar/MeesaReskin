"""Offline tests for the standalone service's image interrogation routes.

The BLIP weights never load here: the captioner's load and forward methods are
monkeypatched, so the tests run without torch, transformers, a GPU or a network.
They pin the request contract, the two routes, HTTP 422 vs 503, and the one
property that keeps the GPU safe -- captioning takes the *same* lock object as
generation.
"""

from __future__ import annotations

import base64
import io
import threading

import pytest
from PIL import Image

from spz_ctl.interrogate import (
    INTERROGATOR_MODELS,
    BlipCaptioner,
    InterrogateUnavailable,
    parse_interrogate_request,
)
from spz_ctl.protocol import PayloadError

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # after importorskip

# The app no longer imports torch at module level (CtlEngine is TYPE_CHECKING
# only), so these route tests need neither diffusers nor a GPU.

INTERROGATE = "/sdapi/v1/interrogate"
INTERROGATORS = "/sdapi/v1/interrogators"


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


class FakeEngine:
    """Just enough of ``CtlEngine`` for ``create_app`` and the lock test."""

    device = "cpu"
    dtype_name = "fp32"

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def inference_lock(self) -> threading.Lock:
        return self._lock

    def generate(self, spec):  # pragma: no cover - routes under test never generate
        raise AssertionError("generation must not run during caption tests")


def _png(width: int = 8, height: int = 8) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (80, 120, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def _b64(raw: bytes | None = None) -> str:
    return base64.b64encode(raw if raw is not None else _png()).decode("ascii")


def _patched(captioner: BlipCaptioner, monkeypatch, text: str = "a wooden barrel"):
    """Skip the 1 GB download and the model forward pass."""
    monkeypatch.setattr(captioner, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(captioner, "_generate", lambda image: text)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    checkpoint = tmp_path / "fake-checkpoint.safetensors"
    checkpoint.write_bytes(b"not really 2 GB")
    engine = FakeEngine()
    captioner = BlipCaptioner(device="cpu", lock=engine.inference_lock)

    from spz_ctl.app import create_app

    app = create_app(
        engine,
        checkpoint_path=checkpoint,
        controlnet_name="control_v11f1p_sd15_depth",
        captioner=captioner,
    )
    with TestClient(app) as client:
        yield client, engine, captioner


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------


def test_parse_accepts_base64_with_and_without_data_prefix() -> None:
    raw = _png()
    bare = parse_interrogate_request({"image": _b64(raw), "model": "clip"})
    assert bare.image_bytes == raw
    assert bare.model == "clip"

    prefixed = parse_interrogate_request(
        {"image": "data:image/png;base64," + _b64(raw), "model": "blip"}
    )
    assert prefixed.image_bytes == raw
    assert prefixed.model == "blip"


def test_parse_defaults_to_clip_and_normalises_case() -> None:
    assert parse_interrogate_request({"image": _b64()}).model == "clip"
    assert parse_interrogate_request({"image": _b64(), "model": " CLIP "}).model == "clip"


def test_parse_rejects_a_missing_image() -> None:
    with pytest.raises(PayloadError, match="image is required"):
        parse_interrogate_request({"model": "clip"})
    with pytest.raises(PayloadError, match="image is required"):
        parse_interrogate_request({"image": "", "model": "clip"})


def test_parse_rejects_unknown_models_with_the_offered_names() -> None:
    with pytest.raises(PayloadError, match="unsupported interrogator") as info:
        parse_interrogate_request({"image": _b64(), "model": "deepdanbooru"})
    message = str(info.value)
    assert "clip" in message and "blip" in message


def test_parse_rejects_a_non_object_body() -> None:
    with pytest.raises(PayloadError):
        parse_interrogate_request([])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HTTP contract
# ---------------------------------------------------------------------------


def test_interrogators_route_lists_both_names(harness) -> None:
    client, _, _ = harness
    response = client.get(INTERROGATORS)
    assert response.status_code == 200
    assert response.json() == {"models": ["clip", "blip"]}
    assert response.json()["models"] == list(INTERROGATOR_MODELS)


def test_interrogate_returns_caption_from_the_patched_pipeline(
    harness, monkeypatch
) -> None:
    client, _, captioner = harness
    _patched(captioner, monkeypatch, "a weathered wooden barrel with iron bands")

    response = client.post(INTERROGATE, json={"image": _b64(), "model": "clip"})

    assert response.status_code == 200
    assert response.json() == {
        "caption": "a weathered wooden barrel with iron bands"
    }


def test_interrogate_accepts_a_data_uri(harness, monkeypatch) -> None:
    client, _, captioner = harness
    seen: list[object] = []

    monkeypatch.setattr(captioner, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(
        captioner, "_generate", lambda image: seen.append(image) or "a bag"
    )

    response = client.post(
        INTERROGATE,
        json={"image": "data:image/png;base64," + _b64(), "model": "blip"},
    )

    assert response.status_code == 200
    assert response.json() == {"caption": "a bag"}
    assert len(seen) == 1
    assert seen[0].size == (8, 8)


def test_bad_base64_is_422_not_500(harness) -> None:
    client, _, _ = harness
    response = client.post(INTERROGATE, json={"image": "A", "model": "clip"})

    assert response.status_code == 422
    assert "base64" in response.json()["detail"].lower()


def test_valid_base64_that_is_not_an_image_is_422(harness, monkeypatch) -> None:
    client, _, captioner = harness
    monkeypatch.setattr(captioner, "_ensure_loaded", lambda: None)
    response = client.post(
        INTERROGATE,
        json={"image": base64.b64encode(b"definitely not a PNG").decode(), "model": "clip"},
    )
    assert response.status_code == 422
    assert "decodable" in response.json()["detail"]


def test_unknown_model_is_422_with_an_actionable_detail(harness) -> None:
    client, _, _ = harness
    response = client.post(INTERROGATE, json={"image": _b64(), "model": "deepdanbooru"})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "unsupported interrogator" in detail
    assert "'clip'" in detail and "'blip'" in detail


def test_load_failure_is_503_not_500(harness, monkeypatch) -> None:
    client, _, captioner = harness

    def fail() -> None:
        raise InterrogateUnavailable(
            "could not load the BLIP captioner from Hugging Face; the first "
            "call downloads about 1 GB. Check the network/proxy, then retry."
        )

    monkeypatch.setattr(captioner, "_ensure_loaded", fail)

    response = client.post(INTERROGATE, json={"image": _b64(), "model": "clip"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "BLIP" in detail and "retry" in detail


def test_oom_during_captioning_is_503_with_an_actionable_message(
    harness, monkeypatch
) -> None:
    client, _, captioner = harness
    monkeypatch.setattr(captioner, "_ensure_loaded", lambda: None)

    def oom(image):
        raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")

    monkeypatch.setattr(captioner, "_generate", oom)

    response = client.post(INTERROGATE, json={"image": _b64(), "model": "clip"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "out of memory" in detail.lower()
    assert "VRAM" in detail


# ---------------------------------------------------------------------------
# One GPU, one lock
# ---------------------------------------------------------------------------


def test_app_captioner_shares_the_generation_lock(tmp_path) -> None:
    checkpoint = tmp_path / "fake.safetensors"
    checkpoint.write_bytes(b"x")
    engine = FakeEngine()

    from spz_ctl.app import create_app

    app = create_app(engine, checkpoint_path=checkpoint, controlnet_name="depth")

    assert app.state.captioner.lock is engine.inference_lock
    assert app.state.captioner.lock is engine._lock


def test_caption_waits_for_the_generation_lock(harness, monkeypatch) -> None:
    """While generation holds the lock, captioning must block (same object)."""
    _, engine, captioner = harness
    monkeypatch.setattr(captioner, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(captioner, "_generate", lambda image: "a barrel")

    started = threading.Event()
    finished = threading.Event()

    def caption_in_thread() -> None:
        started.set()
        captioner.caption(_png())
        finished.set()

    engine.inference_lock.acquire()
    try:
        thread = threading.Thread(target=caption_in_thread, daemon=True)
        thread.start()
        assert started.wait(2.0)
        # Held by "generation": the captioner cannot enter the GPU section.
        assert not finished.wait(0.3)
    finally:
        engine.inference_lock.release()

    assert finished.wait(5.0), "captioner did not proceed after the lock was released"


def test_creation_does_not_download_or_import_torch() -> None:
    """Constructing the captioner is cheap: the weights load on first use."""
    lock = threading.Lock()
    captioner = BlipCaptioner(device="cpu", lock=lock)
    assert not captioner.loaded
    assert captioner.load_seconds is None
    assert captioner.lock is lock
