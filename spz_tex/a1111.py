"""HTTP client for a local Automatic1111 / Forge Stable Diffusion WebUI.

Only the narrow slice of the API that the texture pipeline needs is wrapped:
liveness, sysinfo, the current checkpoint, the ControlNet model list and
``txt2img`` / ``img2img`` generation.  Payload construction lives in
:mod:`spz_tex.payload`; this module owns transport, error translation and
result decoding.

Importing this module performs no network access.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import logging
import re
import warnings
from typing import Any

import requests
from PIL import Image

from .payload import build_img2img_payload, build_txt2img_payload
from .types import GenerationRequest, GenerationResult

__all__ = ["A1111Client", "A1111Error"]

_LOG = logging.getLogger(__name__)

#: Suffix appended by A1111/Forge to model names, e.g.
#: ``"control_v11f1p_sd15_depth [cfd03158]"``.  The ControlNet extension keys
#: ``controlnet_filename_dict`` on this full string, so names are sent verbatim;
#: :func:`_strip_hash` is only for human-readable log and error text.
_HASH_SUFFIX = re.compile(r"\s*\[[0-9a-fA-F]{6,}\]\s*$")

#: Lower-case substrings that identify a usable depth-conditioning model.
_DEPTH_KEYWORDS = ("depth", "sd15-depth", "v11f1p", "midas", "zoe")

#: Body snippet length included in error messages.
_ERROR_BODY_CHARS = 800


def _strip_hash(name: str) -> str:
    """Remove a trailing ``[abcdef12]`` hash from a model name.

    Display only: ControlNet model names must be sent exactly as the server
    listed them, ``[hash]`` included.
    """
    return _HASH_SUFFIX.sub("", name).strip()


class A1111Error(RuntimeError):
    """Raised for every failure that is not a plain ``requests`` exception.

    The message is always intended for an end user: connection problems name
    the command to start, missing-ControlNet problems name the extension, and
    validation failures include the server's response body.
    """


class A1111Client:
    """Client for ``http(s)://host:port`` of an A1111 / Forge WebUI.

    One :class:`requests.Session` is reused for connection pooling.  The read
    timeout defaults to 15 minutes because a 2048x2048 SDXL generation with a
    ControlNet on CPU can legitimately take several minutes.

    Parameters
    ----------
    base_url:
        Root URL of the WebUI, without a trailing ``/``.
    timeout:
        Read timeout in seconds for generation requests.  Discovery calls use
        a short fixed timeout so a dead server fails fast.
    """

    #: Timeout for cheap discovery calls such as ``ping``.
    DISCOVERY_TIMEOUT = 5.0

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7860",
        timeout: float = 900.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

    # -- plumbing ---------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _connection_error(self, exc: Exception) -> A1111Error:
        return A1111Error(
            f"Could not connect to Stable Diffusion WebUI at {self.base_url}. "
            "Start stable-diffusion-webui-forge (or A1111) with the --api flag, "
            "then check the host/port. "
            f"Original error: {exc}"
        )

    def _timeout_error(self, exc: Exception, path: str) -> A1111Error:
        return A1111Error(
            f"Request to {path} timed out after {self.timeout:g}s. "
            "Stable Diffusion may still be working; retry, or increase the "
            "client timeout for very large generations. "
            f"Original error: {exc}"
        )

    def _raise_for_status(self, response: requests.Response, path: str) -> None:
        """Translate a non-2xx response into an actionable :class:`A1111Error`."""
        if response.ok:
            return
        body = (response.text or "").strip()
        snippet = body[:_ERROR_BODY_CHARS]
        if len(body) > _ERROR_BODY_CHARS:
            snippet += "..."
        status = response.status_code

        if status == 404 and path.startswith("/controlnet"):
            raise A1111Error(
                f"The sd-webui-controlnet extension is not available at "
                f"{path} (HTTP 404). Install/enable the extension in the WebUI "
                "and restart it, then retry. "
                f"Server response: {snippet or '<empty>'}"
            )
        if status == 422:
            raise A1111Error(
                f"The WebUI rejected the request to {path} (HTTP 422 validation "
                f"error). Server response: {snippet or '<empty>'}"
            )
        raise A1111Error(
            f"Request to {path} failed with HTTP {status} "
            f"({response.reason}). Server response: {snippet or '<empty>'}"
        )

    def _get_json(
        self, path: str, timeout: float | None = None
    ) -> Any:
        """GET ``path`` and parse JSON, translating every failure."""
        url = self._url(path)
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            response = self.session.get(url, timeout=effective_timeout)
        except requests.exceptions.Timeout as exc:
            raise self._timeout_error(exc, path) from exc
        except requests.exceptions.ConnectionError as exc:
            raise self._connection_error(exc) from exc
        except requests.RequestException as exc:
            raise A1111Error(f"GET {path} failed: {exc}") from exc

        self._raise_for_status(response, path)
        try:
            return response.json()
        except ValueError as exc:
            body = (response.text or "").strip()[:200]
            raise A1111Error(
                f"GET {path} returned a non-JSON body (is {self.base_url} "
                f"really an A1111/Forge API?). Body: {body or '<empty>'}"
            ) from exc

    def _post_json(self, path: str, payload: dict) -> Any:
        """POST ``payload`` as JSON and parse the JSON response."""
        url = self._url(path)
        try:
            response = self.session.post(
                url, data=json.dumps(payload), timeout=self.timeout
            )
        except requests.exceptions.Timeout as exc:
            raise self._timeout_error(exc, path) from exc
        except requests.exceptions.ConnectionError as exc:
            raise self._connection_error(exc) from exc
        except requests.RequestException as exc:
            raise A1111Error(f"POST {path} failed: {exc}") from exc

        self._raise_for_status(response, path)
        try:
            return response.json()
        except ValueError as exc:
            body = (response.text or "").strip()[:200]
            raise A1111Error(
                f"POST {path} returned a non-JSON body. Body: {body or '<empty>'}"
            ) from exc

    # -- discovery --------------------------------------------------------

    def ping(self) -> bool:
        """Return whether the WebUI answers, and never raise.

        Uses ``GET /internal/ping`` (A1111 >= 1.6 / Forge).  Older builds
        without that route are probed via ``GET /sdapi/v1/options`` so a
        working server is not reported dead.  Any connection error, timeout or
        non-2xx status yields ``False``.
        """
        try:
            response = self.session.get(
                self._url("/internal/ping"), timeout=self.DISCOVERY_TIMEOUT
            )
            if response.status_code == 404:
                response = self.session.get(
                    self._url("/sdapi/v1/options"),
                    timeout=self.DISCOVERY_TIMEOUT,
                )
            return bool(response.ok)
        except (requests.RequestException, ValueError):
            return False

    def sysinfo(self) -> dict:
        """Return ``GET /internal/sysinfo`` (platform, versions, extensions)."""
        data = self._get_json("/internal/sysinfo", timeout=self.timeout)
        if not isinstance(data, dict):
            raise A1111Error(
                "/internal/sysinfo did not return a JSON object; "
                f"got {type(data).__name__}"
            )
        return data

    def current_checkpoint(self) -> str | None:
        """Return ``sd_model_checkpoint`` from ``/sdapi/v1/options``.

        ``None`` when the server has no checkpoint loaded or reports an empty
        string.
        """
        options = self._get_json("/sdapi/v1/options")
        if not isinstance(options, dict):
            raise A1111Error("/sdapi/v1/options did not return a JSON object")
        checkpoint = options.get("sd_model_checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            return None
        return _strip_hash(checkpoint)

    def list_controlnet_models(self) -> list[str]:
        """Return available ControlNet model names exactly as the server lists them.

        The ``[hash]`` suffix is **kept**: Forge's
        ``controlnet_filename_dict`` is keyed by ``"name [hash]"``, and
        stripping it makes ``get_controlnet_filename`` raise ``KeyError``
        inside the extension (which Forge then swallows, sampling with no
        ControlNet at all).

        The ``"None"`` sentinel that the extension includes in ``model_list``
        is filtered out because it is not a selectable model.

        Raises
        ------
        A1111Error
            With an explicit "extension is missing" message on HTTP 404.
        """
        data = self._get_json("/controlnet/model_list")
        models = data.get("model_list") if isinstance(data, dict) else data
        if not isinstance(models, list):
            raise A1111Error(
                "/controlnet/model_list did not contain a 'model_list' array; "
                f"got {type(models).__name__}"
            )
        result: list[str] = []
        for entry in models:
            name = str(entry).strip()
            if not name or _strip_hash(name).lower() == "none":
                continue
            result.append(name)
        return result

    def list_ipadapter_modules(self) -> list[str]:
        """Return the server's IP-Adapter preprocessor/module names.

        sd-webui-controlnet exposes IP-Adapter as modules in the regular
        ``/controlnet/module_list``; entries are filtered to names containing
        ``ipadapter`` (for example ``"CLIP-ViT-bigG (IPAdapter)"``).  An empty
        list means the extension is installed but has no IP-Adapter module;
        HTTP 404 raises :class:`A1111Error` from :meth:`_get_json` so the CLI
        can explain how to install it.

        The list is exactly what :func:`spz_tex.payload.ipadapter_unit` needs
        as ``server_modules``; this method never invents a module name.
        """
        data = self._get_json("/controlnet/module_list")
        modules = data.get("module_list") if isinstance(data, dict) else data
        if not isinstance(modules, list):
            raise A1111Error(
                "/controlnet/module_list did not contain a 'module_list' "
                f"array; got {type(modules).__name__}"
            )
        return [
            str(entry).strip()
            for entry in modules
            if "ipadapter" in str(entry).lower()
        ]

    def resolve_controlnet_model(self, name: str) -> str:
        """Map a user-supplied model name onto the server's exact listed name.

        Accepts either the bare name (``control_v11f1p_sd15_depth``) or the
        server's ``name [hash]`` form, and returns the listed spelling so
        Forge's exact-key lookup succeeds.  If the name is unknown, or the
        model list cannot be read, it is returned unchanged and the server
        gets the final say.
        """
        preferred = name.strip()
        if not preferred:
            return preferred
        try:
            available = self.list_controlnet_models()
        except A1111Error as exc:  # discovery must not block generation
            _LOG.debug("Could not resolve %r against the model list: %s", preferred, exc)
            return preferred

        if preferred in available:
            return preferred
        wanted = _strip_hash(preferred).lower()
        for candidate in available:
            if _strip_hash(candidate).lower() == wanted:
                if candidate != preferred:
                    _LOG.info(
                        "Resolved ControlNet model %r to server name %r",
                        preferred,
                        candidate,
                    )
                return candidate
        _LOG.warning(
            "ControlNet model %r is not in the server's model list; "
            "sending it unchanged",
            preferred,
        )
        return preferred

    def pick_depth_controlnet(self, preferred: str | None = None) -> str:
        """Choose a depth ControlNet model, returning the server's exact name.

        Priority: an explicit ``preferred`` name (bare or ``name [hash]``),
        then the first available model matching a depth-ish keyword
        (``depth``, ``sd15-depth``, ``v11f1p``, ``midas``, ``zoe``).  When the
        model is in the server's list, the returned string is copied from
        ``/controlnet/model_list``, so any ``[hash]`` suffix is preserved for
        the wire payload.

        Raises
        ------
        A1111Error
            When the server offers no depth model.  The message lists every
            available model and says what to download, so the user can fix it
            without reading source.
        """
        if preferred:
            return self.resolve_controlnet_model(preferred)

        available = self.list_controlnet_models()
        for name in available:
            lowered = name.lower()
            if any(keyword in lowered for keyword in _DEPTH_KEYWORDS):
                _LOG.debug("Auto-picked depth ControlNet model %r", name)
                return name

        listing = ", ".join(
            repr(_strip_hash(name)) for name in available
        ) or "<none>"
        raise A1111Error(
            "No depth ControlNet model is available in the WebUI. "
            f"Available models: {listing}. "
            "Download a depth model such as 'control_v11f1p_sd15_depth' "
            "(SD1.5) or an SDXL depth ControlNet into the WebUI's "
            "'models/ControlNet' folder, refresh the ControlNet panel in the "
            "UI, then retry. Alternatively pass an explicit model name."
        )

    # -- generation -------------------------------------------------------

    def _warn_on_sdxl_controlnet_mismatch(self, controlnet_model: str) -> None:
        """Warn when the checkpoint and ControlNet model disagree on SDXL.

        Mirrors StableProjectorz's ``apppend_sdxl_ctrlnet_advice_maybe``: the
        check is a name heuristic (``"xl"`` substring), because neither API
        exposes model architecture.  This never fails a request.
        """
        try:
            checkpoint = self.current_checkpoint()
        except A1111Error as exc:  # advice must never block generation
            _LOG.debug("Skipping SDXL advice, checkpoint lookup failed: %s", exc)
            return
        if not checkpoint:
            return
        sd_likely_sdxl = "xl" in checkpoint.lower()
        cn_likely_sdxl = "xl" in controlnet_model.lower()
        if sd_likely_sdxl == cn_likely_sdxl:
            return
        if sd_likely_sdxl:
            detail = (
                f"checkpoint {checkpoint!r} looks like SDXL, but ControlNet "
                f"model {controlnet_model!r} does not"
            )
        else:
            detail = (
                f"checkpoint {checkpoint!r} does not look like SDXL, but "
                f"ControlNet model {controlnet_model!r} does"
            )
        warnings.warn(
            f"Careful: {detail}. Depth conditioning will probably be ignored "
            "or produce poor results; use an SDXL/SD1.5 pair that matches.",
            UserWarning,
            stacklevel=2,
        )

    def generate(self, req: GenerationRequest) -> GenerationResult:
        """Run one ``txt2img`` or ``img2img`` request and decode the images.

        Endpoint selection follows ``req.init_image``: if it is set,
        ``/sdapi/v1/img2img`` is used, otherwise ``/sdapi/v1/txt2img``.

        If a ControlNet image is supplied without a model name, a depth model
        is auto-picked with :meth:`pick_depth_controlnet` and logged.  A
        name-based SDXL/SD1.5 mismatch produces a :class:`UserWarning` but
        never aborts the request.

        Notes
        -----
        Guidance-distilled checkpoints (Flux) are *not* detected here; the
        caller decides when to apply
        :func:`spz_tex.payload.apply_distilled_cfg`, because doing so changes
        the meaning of ``cfg_scale``.

        Raises
        ------
        A1111Error
            On connection failure, timeout, HTTP error (with body snippet),
            malformed JSON or an undecodable image.
        """
        effective = req
        controlnet_model = req.controlnet_model
        if req.controlnet_image is not None and not controlnet_model:
            controlnet_model = self.pick_depth_controlnet()
            _LOG.info(
                "No ControlNet model specified; auto-picked %r",
                controlnet_model,
            )
            effective = dataclasses.replace(req, controlnet_model=controlnet_model)

        if controlnet_model:
            self._warn_on_sdxl_controlnet_mismatch(controlnet_model)

        if effective.init_image is not None:
            path = "/sdapi/v1/img2img"
            payload = build_img2img_payload(effective)
        else:
            path = "/sdapi/v1/txt2img"
            payload = build_txt2img_payload(
                effective, ip_adapter=getattr(effective, "ip_adapter", None)
            )

        data = self._post_json(path, payload)
        if not isinstance(data, dict):
            raise A1111Error(f"{path} returned a JSON {type(data).__name__}, not an object")

        images = self._decode_images(data.get("images"), path)
        info = self._parse_info(data.get("info"))
        seed = self._extract_seed(info)
        return GenerationResult(images=images, seed=seed, info=info, label=req.label)

    def _decode_images(self, encoded: Any, path: str) -> list[Image.Image]:
        """Decode the response's base64 PNG strings into RGB PIL images."""
        if not isinstance(encoded, list) or not encoded:
            raise A1111Error(
                f"{path} returned no images. Check the server console for an "
                "interrupted or failed generation."
            )
        images: list[Image.Image] = []
        for index, entry in enumerate(encoded):
            if not isinstance(entry, str) or not entry:
                raise A1111Error(f"{path} returned a non-base64 image at index {index}")
            # Be tolerant of a data-URI prefix even though A1111 does not add one.
            data = entry.split(",", 1)[-1]
            try:
                raw = base64.b64decode(data)
                image = Image.open(io.BytesIO(raw))
                image.load()
            except Exception as exc:  # Pillow raises a zoo of exception types
                raise A1111Error(
                    f"Could not decode image {index} returned by {path}: {exc}"
                ) from exc
            if image.mode != "RGB":
                image = image.convert("RGB")
            images.append(image)
        return images

    @staticmethod
    def _parse_info(raw_info: Any) -> dict:
        """Parse A1111's ``info`` field, which is a JSON string, into a dict."""
        if isinstance(raw_info, dict):
            return raw_info
        if isinstance(raw_info, str) and raw_info.strip():
            try:
                parsed = json.loads(raw_info)
            except json.JSONDecodeError:
                return {"raw_info": raw_info}
            return parsed if isinstance(parsed, dict) else {"raw_info": parsed}
        return {}

    @staticmethod
    def _extract_seed(info: dict) -> int:
        """Return the seed the server actually used, or ``-1`` if unknown."""
        value = info.get("seed")
        try:
            return int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return -1

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "A1111Client":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
