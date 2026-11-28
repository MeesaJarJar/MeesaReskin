"""Offline tests for mesh captioning (``spz_tex.autoprompt``).

The backend is always a fake: nothing here opens a socket.  The tests pin the
three contracts the CLI relies on -- caption hygiene, the exact interrogate
request, and "never raise on a dead backend".
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image
from support import sphere_arrays

from spz_tex.a1111 import A1111Error
from spz_tex.autoprompt import clean_caption, interrogate, suggest_prompt
from spz_tex.geometry import compute_vertex_normals
from spz_tex.types import MeshData

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class RecordingClient:
    """Records interrogate traffic; optionally advertises a model list."""

    def __init__(self, caption: str = "a bag", models: list[str] | None = None):
        self.caption = caption
        self.models = models
        self.calls: list[tuple[str, dict]] = []
        self.get_calls: list[str] = []

    def _get_json(self, path: str):
        self.get_calls.append(path)
        if self.models is None:
            raise A1111Error("no interrogator listing on this server")
        return self.models

    def _post_json(self, path: str, payload: dict):
        self.calls.append((path, payload))
        return {"caption": self.caption}


class FailingClient:
    def __init__(self, exc: Exception | None = None):
        self.exc = exc or A1111Error("backend is down")

    def _post_json(self, path: str, payload: dict):
        raise self.exc


class NoGetClient(RecordingClient):
    """No ``_get_json``: the model list is unknown and must not gate requests."""

    _get_json = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mesh() -> MeshData:
    vertices, faces, uvs = sphere_arrays(n_lat=5, n_lon=10)
    normals = compute_vertex_normals(vertices, faces)
    return MeshData(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs.astype(np.float32),
        normals=normals,
        name="sphere",
    )


def _image(size: int = 24) -> Image.Image:
    return Image.new("RGB", (size, size), (120, 90, 60))


# ---------------------------------------------------------------------------
# Caption cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a picture of a worn leather bag.", "a worn leather bag"),
        ("An image of  a rusty   barrel!", "a rusty barrel"),
        ("This is a photo of an old wooden crate", "an old wooden crate"),
        ("a picture of a picture of a bag", "a bag"),
        ("   a bag   with   straps   ", "a bag with straps"),
        ("a bag;", "a bag"),
        ('"a bag"', "a bag"),
        ("", ""),
        ("...", ""),
        ("a picture of", ""),
        ("deepdanbooru tags, bag, leather, strap", "deepdanbooru tags, bag, leather, strap"),
    ],
)
def test_clean_caption(raw: str, expected: str):
    assert clean_caption(raw) == expected


def test_clean_caption_tolerates_non_strings():
    assert clean_caption(None) == ""  # type: ignore[arg-type]
    assert clean_caption(42) == ""  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# interrogate
# ---------------------------------------------------------------------------


def test_interrogate_sends_the_documented_request():
    client = NoGetClient(caption="a picture of a canvas tote bag.")
    image = _image(32)

    caption = interrogate(client, image, model="clip")

    assert caption == "a canvas tote bag"
    assert len(client.calls) == 1
    path, payload = client.calls[0]
    assert path == "/sdapi/v1/interrogate"
    assert set(payload) == {"image", "model"}
    assert payload["model"] == "clip"

    decoded = base64.b64decode(payload["image"])
    with Image.open(io.BytesIO(decoded)) as sent:
        assert sent.format == "PNG"
        assert sent.size == (32, 32)


def test_interrogate_accepts_deepdanbooru_when_listed():
    client = RecordingClient(
        caption="1girl, bag, outdoors", models=["clip", "deepdanbooru"]
    )
    caption = interrogate(client, _image(), model="deepdanbooru")

    assert caption == "1girl, bag, outdoors"
    assert client.calls[0][1]["model"] == "deepdanbooru"
    assert client.get_calls == ["/sdapi/v1/interrogators"]


def test_interrogate_skips_a_model_the_server_does_not_list():
    client = RecordingClient(caption="never sent", models=["clip"])
    assert interrogate(client, _image(), model="deepdanbooru") == ""
    assert client.calls == []


def test_interrogate_returns_empty_on_http_failure():
    client = FailingClient(A1111Error("HTTP 500: interrogate exploded"))
    assert interrogate(client, _image()) == ""


def test_interrogate_returns_empty_on_unexpected_failure():
    client = FailingClient(ValueError("malformed response"))
    assert interrogate(client, _image()) == ""


def test_interrogate_tolerates_an_empty_or_missing_caption():
    class EmptyClient(RecordingClient):
        def _post_json(self, path: str, payload: dict):
            self.calls.append((path, payload))
            return {}

    assert interrogate(EmptyClient(), _image()) == ""
    assert interrogate(RecordingClient(caption="   "), _image()) == ""


# ---------------------------------------------------------------------------
# suggest_prompt
# ---------------------------------------------------------------------------


def test_suggest_prompt_returns_a_clean_caption():
    client = NoGetClient(caption="A picture of a battered leather satchel.")
    prompt = suggest_prompt(client, _mesh(), res=48)

    assert prompt == "a battered leather satchel"
    assert client.calls[0][0] == "/sdapi/v1/interrogate"
    # The payload image is the rendered preview, not the input mesh.
    decoded = base64.b64decode(client.calls[0][1]["image"])
    with Image.open(io.BytesIO(decoded)) as sent:
        assert sent.size == (48, 48)


def test_suggest_prompt_appends_style():
    client = NoGetClient(caption="a leather satchel.")
    prompt = suggest_prompt(client, _mesh(), res=32, style="studio product shot")
    assert prompt == "a leather satchel, studio product shot"


def test_suggest_prompt_uses_a_supplied_atlas():
    client = NoGetClient(caption="a green bag")
    atlas = Image.new("RGB", (32, 32), (40, 160, 70))
    prompt = suggest_prompt(client, _mesh(), res=32, atlas=atlas)
    assert prompt == "a green bag"


def test_suggest_prompt_returns_empty_when_the_backend_fails():
    prompt = suggest_prompt(FailingClient(), _mesh(), res=32)
    assert prompt == ""


def test_suggest_prompt_does_not_return_style_without_a_caption():
    prompt = suggest_prompt(
        FailingClient(), _mesh(), res=32, style="studio product shot"
    )
    assert prompt == ""
