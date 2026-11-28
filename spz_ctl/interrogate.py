"""Image captioning for the standalone service (``/sdapi/v1/interrogate``).

``spz_tex.autoprompt`` renders a mesh, posts the PNG to the A1111 interrogation
route and uses the returned sentence as a starting prompt.  A1111/Forge expose
``clip`` as the default interrogator name, so that is the name clients send --
but CLIP is a matching model, not a captioner: it cannot produce a sentence.
This service therefore runs BLIP (``Salesforce/blip-image-captioning-base``)
for **both** advertised names: ``clip`` is an API-compatibility alias and
``blip`` is the truthful one.  See :data:`INTERROGATOR_MODELS`.

The module is import-light on purpose (no torch, no transformers, no Pillow at
import time) so the request contract can be unit-tested without the GPU stack.
The weights are loaded lazily on the first caption, kept in memory afterwards,
and every forward pass runs under the engine's **generation lock**: one GPU,
one job at a time, whether that job is a diffusion run or a caption.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import threading
import time
from typing import Any

from .protocol import PayloadError, decode_image

__all__ = [
    "INTERROGATOR_MODELS",
    "MODEL_ID",
    "BlipCaptioner",
    "Caption",
    "InterrogateRequest",
    "InterrogateUnavailable",
    "parse_interrogate_request",
]

_LOG = logging.getLogger(__name__)

#: Hugging Face checkpoint.  ``base`` (~1 GB with the processor) is enough for
#: one-sentence captions; ``large`` would add VRAM and latency for no benefit
#: to a texture prompt.
MODEL_ID = "Salesforce/blip-image-captioning-base"

#: Names accepted by ``POST /sdapi/v1/interrogate`` and advertised by
#: ``GET /sdapi/v1/interrogators``.  Both run BLIP -- see the module docstring.
INTERROGATOR_MODELS = ("clip", "blip")

#: The name that describes what actually runs; used in logs and errors.
CANONICAL_MODEL = "blip"

#: Captions are one short sentence; 32 new tokens is generous and bounds the
#: worst-case decode time on a 512 px image.
MAX_NEW_TOKENS = 32


class InterrogateUnavailable(RuntimeError):
    """The captioner cannot run (weights missing, GPU OOM); maps to HTTP 503.

    Distinct from :class:`~spz_ctl.protocol.PayloadError` (a bad request, 422):
    the request is fine, the backend is not.
    """


@dataclasses.dataclass(frozen=True)
class InterrogateRequest:
    """A validated caption request, independent of torch and HTTP."""

    image_bytes: bytes
    #: Name as requested (``clip`` or ``blip``); it does not change the model.
    model: str


@dataclasses.dataclass(frozen=True)
class Caption:
    """One caption plus the timings the service logs and tests can inspect."""

    text: str
    model: str
    elapsed_s: float
    load_s: float


def parse_interrogate_request(payload: Any) -> InterrogateRequest:
    """Validate an ``/sdapi/v1/interrogate`` body.

    ``image`` is base64 (a ``data:image/png;base64,`` prefix is tolerated, as
    for the ControlNet payload).  ``model`` defaults to ``clip``, matching
    A1111 and :mod:`spz_tex.autoprompt`; unknown names raise
    :class:`PayloadError` with the two names this service actually offers.

    Raises
    ------
    PayloadError
        Non-object body, missing/undecodable image, or unsupported model.
    """
    if not isinstance(payload, dict):
        raise PayloadError(
            f"request body must be a JSON object, got {type(payload).__name__}"
        )

    raw = decode_image(payload.get("image"), "image")
    if raw is None:
        raise PayloadError(
            "image is required: send a base64-encoded PNG or JPEG in the "
            "'image' field (a data:image/...;base64, prefix is accepted)"
        )

    requested = str(payload.get("model") or "clip").strip().lower()
    if requested not in INTERROGATOR_MODELS:
        offered = ", ".join(f"'{name}'" for name in INTERROGATOR_MODELS)
        raise PayloadError(
            f"unsupported interrogator {requested!r}; this service offers "
            f"{offered} (both are BLIP captioning; 'clip' is an API-compatible "
            "alias)"
        )

    return InterrogateRequest(image_bytes=raw, model=requested)


def _decode_pillow(raw: bytes):
    """Decode image bytes to a fresh RGB PIL image, or raise ``PayloadError``."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            return opened.convert("RGB")
    except Exception as exc:  # Pillow raises many exception types
        raise PayloadError(
            f"image is not a decodable PNG or JPEG: {exc}"
        ) from exc


def _is_cuda_oom(exc: BaseException) -> bool:
    """True for torch's ``OutOfMemoryError`` without importing torch eagerly."""
    if type(exc).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError"):
        return True
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


_OOM_LOAD = (
    "CUDA ran out of memory while loading the BLIP captioner (~1 GB, in "
    "addition to the loaded SD1.5 checkpoint and ControlNet). Stop a Forge "
    "generation or another GPU job, then retry."
)

_OOM_RUN = (
    "CUDA ran out of memory while captioning. The BLIP captioner needs about "
    "1 GB of VRAM on top of the diffusion pipeline; stop a Forge generation "
    "or another GPU job, then retry."
)


class BlipCaptioner:
    """Lazily loaded BLIP captioner sharing the engine's inference lock.

    Parameters
    ----------
    device:
        Torch device string of the service (``cuda``, ``cuda:N`` or ``cpu``).
        The captioner uses fp16 on CUDA and fp32 everywhere else, independently
        of the checkpoint's dtype.
    lock:
        The **same** lock :class:`spz_ctl.pipeline.CtlEngine` takes around a
        diffusion run.  Captioning and generation cannot interleave on one GPU.
    model_id:
        Hugging Face repository; overridable for tests and mirrors.
    """

    def __init__(
        self,
        *,
        device: str,
        lock: threading.Lock,
        model_id: str = MODEL_ID,
    ) -> None:
        self.device = str(device or "cpu")
        self.lock = lock
        self.model_id = model_id
        self.load_seconds: float | None = None
        self.calls = 0

        self._load_lock = threading.Lock()
        self._processor = None
        self._model = None
        self._dtype = None

    # -- loading ----------------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        """Download and load the weights once; cache them on the instance.

        The caller holds :attr:`lock`, so this cannot overlap a diffusion run
        (``model.to(device)`` allocates ~1 GB on the same GPU).
        """
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self._load()

    def _load(self) -> None:
        started = time.perf_counter()
        try:
            import torch
            from transformers import (
                BlipForConditionalGeneration,
                BlipProcessor,
            )
        except Exception as exc:  # pragma: no cover - Forge venv has both
            raise InterrogateUnavailable(
                "image interrogation needs 'transformers' and 'torch' in the "
                f"service interpreter, but importing them failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        _LOG.info(
            "loading BLIP captioner %s on %s (%s); the first call downloads "
            "about 1 GB from Hugging Face",
            self.model_id,
            self.device,
            "fp16" if dtype is torch.float16 else "fp32",
        )
        try:
            processor = BlipProcessor.from_pretrained(self.model_id)
            model = BlipForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype
            )
            model.to(self.device)
            model.eval()
        except Exception as exc:
            self._processor = None
            self._model = None
            self._dtype = None
            if self.device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception as cache_exc:  # noqa: BLE001 - best effort
                    _LOG.debug("could not empty the CUDA cache: %s", cache_exc)
            if _is_cuda_oom(exc):
                raise InterrogateUnavailable(_OOM_LOAD) from exc
            raise InterrogateUnavailable(
                f"could not load the BLIP captioner {self.model_id!r} from "
                f"Hugging Face: {type(exc).__name__}: {exc}. The first call "
                "downloads about 1 GB into HF_HOME; check the network/proxy "
                "and that the Hugging Face cache is writable, then retry."
            ) from exc

        self._processor = processor
        self._model = model
        self._dtype = dtype
        self.load_seconds = time.perf_counter() - started
        _LOG.info(
            "BLIP captioner ready in %.1fs (download + load), %s on %s",
            self.load_seconds,
            "fp16" if dtype is torch.float16 else "fp32",
            self.device,
        )

    # -- inference --------------------------------------------------------

    def caption(self, image_bytes: bytes, *, model: str = "clip") -> Caption:
        """Caption one encoded image, serialised against generation.

        Raises
        ------
        PayloadError
            The bytes are not a decodable image (HTTP 422).
        InterrogateUnavailable
            Weights cannot load or the GPU is out of memory (HTTP 503).
        """
        image = _decode_pillow(image_bytes)
        with self.lock:
            self._ensure_loaded()
            started = time.perf_counter()
            try:
                text = self._generate(image)
            except Exception as exc:
                self._release_after_failure()
                if _is_cuda_oom(exc):
                    raise InterrogateUnavailable(_OOM_RUN) from exc
                _LOG.exception("BLIP captioning failed")
                raise InterrogateUnavailable(
                    f"BLIP captioning failed: {type(exc).__name__}: {exc}"
                ) from exc
            elapsed = time.perf_counter() - started

        self.calls += 1
        clean = " ".join(str(text or "").split())
        if self.calls == 1:
            _LOG.info(
                "first caption in %.2fs (load %.1fs, inference %.2fs): %r",
                elapsed + (self.load_seconds or 0.0),
                self.load_seconds or 0.0,
                elapsed,
                clean,
            )
        else:
            _LOG.info("caption in %.2fs (warm): %r", elapsed, clean)
        return Caption(
            text=clean,
            model=CANONICAL_MODEL,
            elapsed_s=elapsed,
            load_s=self.load_seconds or 0.0,
        )

    def _generate(self, image) -> str:
        """Run BLIP on one PIL image.  Separated so tests can fake the model."""
        import torch

        assert self._processor is not None and self._model is not None
        inputs = self._processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device=self.device, dtype=self._dtype
        )
        with torch.inference_mode():
            ids = self._model.generate(
                pixel_values=pixel_values, max_new_tokens=MAX_NEW_TOKENS
            )
        return self._processor.decode(ids[0], skip_special_tokens=True)

    def _release_after_failure(self) -> None:
        """Free the CUDA allocator cache after an OOM; keep the model loaded."""
        if not self.device.startswith("cuda"):
            return
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - best effort
            _LOG.debug("could not empty the CUDA cache: %s", exc)
