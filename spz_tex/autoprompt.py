"""Turn a mesh into a caption a diffusion prompt can start from.

The pipeline already has everything needed to *look* at a model: a software
renderer (:mod:`spz_tex.preview`), camera framing (:mod:`spz_tex.coverage`) and
an A1111/Forge HTTP client (:mod:`spz_tex.a1111`).  This module glues them
together: render the mesh from a flattering three-quarter view, send the PNG to
``/sdapi/v1/interrogate`` and turn the returned sentence into a prompt fragment.

Degradation is deliberately quiet at the CLI boundary and loud in the log: any
transport error, missing interrogator or malformed response yields ``""`` plus a
``logging`` warning.  Callers can therefore always append the result to a prompt
without guarding against exceptions, while an operator reading the log still
sees *why* the caption is empty.

Only the ``clip`` interrogator is guaranteed to exist; ``deepdanbooru`` and any
other model the server lists are used when present.  Availability is checked
against ``GET /sdapi/v1/interrogators`` when that route exists (Forge and recent
A1111).  A server without the route is trusted to reject an unknown model
itself, and that rejection is translated into the same logged ``""``.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from . import preview
from .coverage import frame_view
from .geometry import build_uv_layout

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from PIL import Image

    from .types import MeshData, UvLayout

__all__ = ["clean_caption", "interrogate", "suggest_prompt"]

_LOG = logging.getLogger(__name__)

#: Interrogate endpoint and default model.
_INTERROGATE_PATH = "/sdapi/v1/interrogate"
_INTERROGATORS_PATH = "/sdapi/v1/interrogators"
_DEFAULT_MODEL = "clip"

#: Flat mid-grey atlas used when the mesh has no baked texture yet.  Mid-grey is
#: what CLIP was fed during training as "a grey untextured object", so it yields
#: a shape/object caption instead of colours invented from a dark background.
_PLACEHOLDER_RGB = (128, 128, 128)

#: Three-quarter view direction (azimuth ~35 deg, elevation ~20 deg, Y-up).
_VIEW_DIRECTION = np.array([0.52, 0.34, 0.78], dtype=np.float64)

#: Sentence openers an interrogator likes to add.  They cost prompt tokens and
#: carry no conditioning signal beyond "this is an image".
_PREFIX_PATTERN = re.compile(
    r"^(?:(?:this|it)\s+is\s+(?:a|an|the)\s+)?"
    r"(?:a|an|the)?\s*"
    r"(?:(?:3d|3-d|three-dimensional)\s+)?"
    r"(?:picture|image|photo|photograph|rendering|illustration|drawing|"
    r"snapshot|screenshot|painting)\s+(?:of|showing)(?:\s+|$)",
    re.IGNORECASE,
)

#: Trailing punctuation (and wrapping quotes) stripped from a caption.
_TRAILING_PUNCTUATION = " \t\r\n.,;:!?\"'`"


def clean_caption(text: str) -> str:
    """Normalise an interrogator caption into a prompt fragment.

    * collapses every run of whitespace to one space and trims the ends;
    * drops leading ``"a picture of"`` / ``"an image of"`` style openers
      (repeatedly, so ``"This is a photo of a picture of a bag"`` cleans fully);
    * strips trailing punctuation and wrapping quotes.

    The function is total: non-string input and empty captions yield ``""``.
    """
    if not isinstance(text, str):
        return ""
    cleaned = " ".join(text.split())
    while True:
        stripped = _PREFIX_PATTERN.sub("", cleaned, count=1).strip()
        if stripped == cleaned:
            break
        cleaned = stripped
    cleaned = cleaned.strip(_TRAILING_PUNCTUATION)
    # A caption that was only punctuation/openers becomes empty.
    return cleaned.strip()


def interrogate(
    client: Any,
    image: Image.Image,
    *,
    model: str = _DEFAULT_MODEL,
) -> str:
    """Caption ``image`` with the WebUI's interrogator and return clean text.

    Parameters
    ----------
    client:
        An :class:`spz_tex.a1111.A1111Client` (or any object exposing the same
        private JSON transport: ``_post_json(path, payload)`` and optionally
        ``_get_json(path)``/``_url(path)``/``session``).  No other client API is
        touched.
    image:
        PIL image to describe.  Sent as a base64 PNG.
    model:
        Interrogator name, ``"clip"`` by default.  ``"deepdanbooru"`` works when
        the server lists it.

    Returns
    -------
    str
        Cleaned caption, or ``""`` on any failure.  Never raises: a failed
        caption must not take down a texture run.
    """
    from PIL import Image

    if not isinstance(image, Image.Image):
        _LOG.warning("Interrogate skipped: expected a PIL image, got %r", type(image))
        return ""

    name = str(model or _DEFAULT_MODEL).strip() or _DEFAULT_MODEL
    available = _available_interrogators(client)
    if available is not None and name not in available:
        _LOG.warning(
            "Interrogator %r is not offered by the server (available: %s); "
            "skipping the caption",
            name,
            ", ".join(available) or "<none>",
        )
        return ""

    payload = {"image": _encode_png(image), "model": name}
    try:
        data = _post_json(client, _INTERROGATE_PATH, payload)
        caption = _extract_caption(data)
    except Exception as exc:  # noqa: BLE001 - never raise into the CLI
        _LOG.warning("Interrogate with %r failed: %s", name, exc)
        return ""

    cleaned = clean_caption(caption)
    if not cleaned:
        _LOG.warning("Interrogator %r returned an empty caption", name)
    return cleaned


def suggest_prompt(
    client: Any,
    mesh: MeshData,
    *,
    res: int = 512,
    style: str | None = None,
    atlas: Image.Image | None = None,
    layout: UvLayout | None = None,
    model: str = _DEFAULT_MODEL,
) -> str:
    """Render ``mesh`` from a three-quarter view and caption it.

    Parameters
    ----------
    client:
        WebUI client, as for :func:`interrogate`.
    mesh:
        Normalised mesh.  The render uses the real atlas when one is supplied
        (or attached to the mesh as ``mesh.atlas``); otherwise a flat mid-grey
        atlas is used so the caption describes shape and material-neutral form
        rather than missing-texture black.
    res:
        Square render edge length in pixels.
    style:
        Optional style suffix appended to a non-empty caption, e.g.
        ``"worn leather texture"``.  It is *not* returned on its own when
        captioning fails.
    atlas, layout:
        Optional explicit texture and layout.  ``layout`` defaults to
        :func:`spz_tex.geometry.build_uv_layout`; it is only consulted when an
        atlas exists.
    model:
        Interrogator name.

    Returns
    -------
    str
        Cleaned caption (optionally ``", <style>"``), or ``""`` when the render
        or the backend failed.  Never raises.
    """
    from PIL import Image

    try:
        size = max(int(res), 16)
        texture = atlas if atlas is not None else getattr(mesh, "atlas", None)
        if not isinstance(texture, Image.Image):
            texture = Image.new("RGB", (64, 64), _PLACEHOLDER_RGB)

        uv_layout = layout or getattr(mesh, "layout", None)
        if uv_layout is None:
            uv_layout = build_uv_layout(mesh)

        view = frame_view(
            mesh,
            _VIEW_DIRECTION,
            width=size,
            height=size,
        )
        image = preview.render_textured(mesh, texture, uv_layout, view)
    except Exception as exc:  # noqa: BLE001 - render problems must not crash
        _LOG.warning("Could not render a preview for the prompt: %s", exc)
        return ""

    caption = interrogate(client, image, model=model)
    if not caption:
        return ""

    suffix = clean_caption(style) if style else ""
    if suffix:
        return f"{caption}, {suffix}"
    return caption


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def _encode_png(image: Image.Image) -> str:
    """Base64-encoded PNG bytes, without a data-URI prefix (A1111's format)."""

    buffer = io.BytesIO()
    converted = image if image.mode == "RGB" else image.convert("RGB")
    converted.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _post_json(client: Any, path: str, payload: dict) -> Any:
    """POST JSON through whatever transport ``client`` exposes.

    :class:`~spz_tex.a1111.A1111Client` keeps the useful error translation in
    its private ``_post_json``; reusing it means interrogate reports exactly the
    same connection/timeout/HTTP messages as generation.  A minimal fake client
    only needs that one method, which also keeps the offline tests honest.
    """
    poster = getattr(client, "_post_json", None)
    if callable(poster):
        return poster(path, payload)

    session = getattr(client, "session", None)
    if session is None:  # pragma: no cover - caller supplied a broken client
        raise RuntimeError(
            f"{type(client).__name__} does not provide _post_json() or a session"
        )
    url_builder = getattr(client, "_url", None)
    url = url_builder(path) if callable(url_builder) else path
    response = session.post(url, json=payload, timeout=getattr(client, "timeout", 60))
    if hasattr(response, "raise_for_status"):
        response.raise_for_status()
    return response.json()


def _available_interrogators(client: Any) -> list[str] | None:
    """Names from ``GET /sdapi/v1/interrogators``, or ``None`` when unknown.

    ``None`` means "do not gate the request": either the client has no GET
    transport or the server predates the route.  An empty list is a real answer
    (the server lists no interrogators) and is respected.
    """
    getter = getattr(client, "_get_json", None)
    if not callable(getter):
        return None
    try:
        data = getter(_INTERROGATORS_PATH)
    except Exception as exc:  # noqa: BLE001 - optional discovery only
        _LOG.debug("Interrogator list unavailable (%s); assuming requested model", exc)
        return None

    names: list[str] = []
    if isinstance(data, list):
        names = [str(entry).strip() for entry in data if str(entry).strip()]
    elif isinstance(data, dict):
        for key in ("interrogators", "models", "model_list"):
            entries = data.get(key)
            if isinstance(entries, list):
                names = [str(entry).strip() for entry in entries if str(entry).strip()]
                break
    else:
        return None
    return names


def _extract_caption(data: Any) -> str:
    """Pull the caption string out of an interrogate response."""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for key in ("caption", "text", "result"):
            value = data.get(key)
            if isinstance(value, str):
                return value
    return ""
