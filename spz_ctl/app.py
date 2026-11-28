"""FastAPI routes implementing the A1111 subset used by spz-tex.

The routes intentionally mirror what :class:`spz_tex.a1111.A1111Client` calls
and nothing more.  Model state is owned by a single :class:`CtlEngine` created
by :mod:`spz_ctl.serve`; this module never loads weights itself, so importing it
is cheap and the routes can be exercised with a fake engine in tests.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import platform
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Body, FastAPI, HTTPException

from . import __version__
from .interrogate import (
    INTERROGATOR_MODELS,
    BlipCaptioner,
    InterrogateUnavailable,
    parse_interrogate_request,
)
from .protocol import PayloadError, info_json, parse_request

if TYPE_CHECKING:  # pragma: no cover - keeps this module importable without torch
    from .pipeline import CtlEngine

__all__ = ["create_app"]

_LOG = logging.getLogger(__name__)

#: Length of the A1111-style short model hash.
_HASH_CHARS = 10


class _ModelFingerprint:
    """Lazily compute the checkpoint's short SHA-256, as A1111 does.

    Hashing the whole 2 GB file takes a few seconds, so it runs on a daemon
    thread started when the app is created.  ``GET /sdapi/v1/sd-models`` waits
    for it (a client asking for the model list wants an honest hash);
    ``GET /sdapi/v1/options`` returns the bare filename until it is ready.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.filename = self.path.name
        self.model_name = self.path.stem
        self._hash: str | None = None
        self._thread = threading.Thread(
            target=self._compute, name="model-hash", daemon=True
        )
        self._thread.start()

    def _compute(self) -> None:
        try:
            digest = hashlib.sha256()
            with self.path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._hash = digest.hexdigest()[:_HASH_CHARS]
            _LOG.info("checkpoint hash %s [%s]", self.filename, self._hash)
        except OSError as exc:  # pragma: no cover - startup already read the file
            _LOG.warning("could not hash %s: %s", self.path, exc)

    def wait_hash(self, timeout: float = 60.0) -> str:
        self._thread.join(timeout)
        return self._hash or ""

    def title(self, *, wait: bool = False) -> str:
        short = self.wait_hash() if wait else (self._hash or "")
        return f"{self.filename} [{short}]" if short else self.filename


def create_app(
    engine: CtlEngine,
    *,
    checkpoint_path: str | Path,
    controlnet_name: str,
    captioner: BlipCaptioner | None = None,
) -> FastAPI:
    """Build the FastAPI app around a loaded ``engine``.

    ``checkpoint_path`` only feeds the model-list/options metadata; weights are
    already in ``engine``.  ``captioner`` is injectable for tests; by default it
    shares ``engine.inference_lock`` so captioning cannot overlap generation.
    """
    if captioner is None:
        captioner = BlipCaptioner(
            device=engine.device, lock=engine.inference_lock
        )
    app = FastAPI(
        title="spz-ctl depth ControlNet service",
        version=__version__,
        docs_url=None,
        redoc_url=None,
    )
    fingerprint = _ModelFingerprint(Path(checkpoint_path))
    # Exposed for tests and operators inspecting /internal state; the routes
    # below close over the same object.
    app.state.captioner = captioner

    def _fingerprint() -> dict[str, Any]:
        short = fingerprint.wait_hash()
        return {
            "title": fingerprint.title(wait=True),
            "model_name": fingerprint.model_name,
            "hash": short,
            "sha256": short,
            "filename": str(fingerprint.path),
        }

    @app.get("/internal/ping")
    def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/internal/sysinfo")
    def sysinfo() -> dict[str, Any]:
        return {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "spz_ctl": __version__,
            "device": engine.device,
            "dtype": engine.dtype_name,
        }

    @app.get("/sdapi/v1/options")
    def options() -> dict[str, Any]:
        return {
            "sd_model_checkpoint": fingerprint.title(wait=False),
            "sd_vae": "Automatic",
        }

    @app.get("/sdapi/v1/sd-models")
    def sd_models() -> list[dict[str, Any]]:
        return [_fingerprint()]

    @app.get("/controlnet/model_list")
    def controlnet_models() -> dict[str, list[str]]:
        # Bare filename: this service exposes one built-in model and resolves it
        # by stem.  Clients that send names verbatim will forward exactly this.
        return {"model_list": [controlnet_name]}

    @app.get("/controlnet/version")
    def controlnet_version() -> dict[str, str]:
        return {"version": f"spz-ctl {__version__}"}

    @app.get("/sdapi/v1/progress")
    def progress() -> dict[str, Any]:
        # Generation is synchronous; there is no separable progress state to
        # report, and inventing one would be a lie.
        return {"progress": 0.0, "state": {}, "current_image": None}

    def _generate(payload: Any, mode: str) -> dict[str, Any]:
        try:
            spec = parse_request(payload, mode=mode)
            output = engine.generate(spec)
        except PayloadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:  # keep the server up, report the reason
            _LOG.exception("generation failed")
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc
        return {
            "images": [
                base64.b64encode(png).decode("ascii") for png in output.images
            ],
            "info": info_json(output.info),
            "parameters": output.info,
        }

    @app.post("/sdapi/v1/txt2img")
    def txt2img(payload: Annotated[Any, Body(...)]) -> dict[str, Any]:
        return _generate(payload, "txt2img")

    @app.post("/sdapi/v1/img2img")
    def img2img(payload: Annotated[Any, Body(...)]) -> dict[str, Any]:
        return _generate(payload, "img2img")

    @app.get("/sdapi/v1/interrogators")
    def interrogators() -> dict[str, list[str]]:
        # "clip" is an API-compatibility alias: A1111 clients (including
        # spz_tex.autoprompt) ask for it, but the captioner behind both names
        # is BLIP -- CLIP cannot generate a caption sentence.
        return {"models": list(INTERROGATOR_MODELS)}

    @app.post("/sdapi/v1/interrogate")
    def interrogate_image(payload: Annotated[Any, Body(...)]) -> dict[str, str]:
        try:
            request = parse_interrogate_request(payload)
            caption = captioner.caption(request.image_bytes, model=request.model)
        except PayloadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InterrogateUnavailable as exc:
            # 503, not 500: the request was valid; the captioner (weights/GPU)
            # is temporarily unavailable and the client may retry.
            _LOG.warning("interrogation unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # keep the service up, report the reason
            _LOG.exception("interrogation failed")
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc
        return {"caption": caption.text}

    return app
