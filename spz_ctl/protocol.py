"""Pure request/response translation for the A1111-compatible ControlNet API.

Everything here is stdlib only (no torch, no PIL, no diffusers), so the payload
contract can be unit-tested on a machine without a GPU.  The heavy lifting --
decoding PNG bytes into tensors, choosing weights, sampling -- belongs to
:mod:`spz_ctl.pipeline`.

The accepted payload subset is the one :mod:`spz_tex.payload` emits:

* top-level ``prompt``, ``negative_prompt``, ``steps``, ``cfg_scale``, ``seed``,
  ``width``, ``height``, ``sampler_name``, ``scheduler``/``scheduler_name``,
  ``batch_size``, ``n_iter``;
* ``init_images[0]`` + ``denoising_strength`` for img2img;
* ``mask`` + ``mask_blur`` + ``inpainting_mask_invert`` for masked img2img.
  A mask is only accepted together with an init image: this service has no
  txt2img inpainting route, so ``mask`` without ``init_images[0]`` is a 422
  (see :func:`parse_request`) rather than a silently ignored field;
* ``alwayson_scripts.controlnet.args[0]`` with ``enabled``, ``image`` (base64
  PNG, optionally a ``data:`` URI), ``model``, ``weight``,
  ``guidance_start`` and ``guidance_end``.

Preprocessors are intentionally ignored: this service only accepts a
**pre-rendered** depth image (the spz-tex CLI renders one per view).  There is
no model download, no annotator, no resize mode -- the image is passed to the
ControlNet UNet as given, mirrored to RGB and resized to the generation size by
diffusers.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import json
import logging
import random
import re
from typing import Any

__all__ = [
    "AppliedControl",
    "ControlUnit",
    "PayloadError",
    "RequestSpec",
    "SchedulerSpec",
    "build_info",
    "controlnet_line",
    "decode_image",
    "parse_request",
    "resolve_sampler",
    "resolve_seed",
]

_LOG = logging.getLogger(__name__)

#: A1111/Forge append ``" [abcdef12]"`` to model names; the extension matches on
#: the bare filename, so the suffix is stripped on input.
_HASH_SUFFIX = re.compile(r"\s*\[[0-9a-fA-F]{6,}\]\s*$")

#: ``"None"`` is the extension's sentinel for "no model selected".
_NO_MODEL = {"none", "null", ""}

#: Sampler names are matched after lower-casing, dropping a trailing
#: ``Karras`` token and collapsing whitespace.
_SPACE = re.compile(r"\s+")

#: Seeds are unsigned 32-bit values in the A1111 API.
_SEED_LIMIT = 2**32

#: Defaults match the A1111 txt2img API, not the spz-tex CLI, so a bare
#: ``{"prompt": ...}`` behaves like the WebUI would.
DEFAULT_STEPS = 28
DEFAULT_CFG = 7.0
DEFAULT_SIZE = 512
DEFAULT_SAMPLER = "DPM++ 2M"
DEFAULT_SCHEDULER = "Karras"
DEFAULT_DENOISE = 0.75
#: A1111 ``mask_blur`` default.  The value feathers the *post-composite* edge
#: (see :mod:`spz_ctl.mask`), it does not seed a latent inpaint region.
DEFAULT_MASK_BLUR = 4
_MAX_MASK_BLUR = 64

#: Image dimensions must be latents-compatible.  Round down to a multiple of 8
#: with a floor of 64, the smallest size every SD1.5 ControlNet accepts.
_SIZE_STEP = 8
_MIN_SIZE = 64
_MAX_STEPS = 150
_MAX_CFG = 30.0


class PayloadError(ValueError):
    """A request body that cannot be turned into a :class:`RequestSpec`."""


@dataclasses.dataclass(frozen=True)
class ControlUnit:
    """One usable ControlNet unit parsed from ``alwayson_scripts``.

    ``image_bytes`` is the decoded PNG/JPEG payload, not base64: the pipeline
    can hand it straight to Pillow.  A unit whose ``enabled`` flag is false or
    whose ``image`` is null never reaches this dataclass -- :func:`parse_request`
    returns ``control=None`` instead, because "disabled" and "absent" must be
    indistinguishable downstream.
    """

    image_bytes: bytes
    model: str | None
    weight: float
    guidance_start: float
    guidance_end: float


@dataclasses.dataclass(frozen=True)
class AppliedControl:
    """What the sampler actually used, for the ``ControlNet 0`` infotext line.

    The requested model name is not copied here blindly: the service owns one
    depth ControlNet, so an unknown/aliased request name resolves to the loaded
    model and this object reports that model truthfully.
    """

    model: str
    weight: float
    guidance_start: float
    guidance_end: float


@dataclasses.dataclass(frozen=True)
class RequestSpec:
    """A validated generation request, independent of HTTP and torch.

    ``seed`` is left as sent (``-1`` means "pick one") until
    :func:`resolve_seed` is called, so the caller can record the value the
    sampler actually used in the response.
    """

    prompt: str
    negative_prompt: str = ""
    steps: int = DEFAULT_STEPS
    cfg_scale: float = DEFAULT_CFG
    seed: int = -1
    width: int = DEFAULT_SIZE
    height: int = DEFAULT_SIZE
    sampler_name: str = DEFAULT_SAMPLER
    scheduler_name: str = DEFAULT_SCHEDULER
    batch_size: int = 1
    n_iter: int = 1
    mode: str = "txt2img"
    init_image: bytes | None = None
    denoising_strength: float = DEFAULT_DENOISE
    #: Decoded inpainting mask.  Only meaningful together with ``init_image``;
    #: the pipeline composites the result through it instead of doing a true
    #: latent inpaint (see :mod:`spz_ctl.mask`).
    mask: bytes | None = None
    #: Feather radius for that composite, in pixels (A1111 ``mask_blur``).
    mask_blur: int = DEFAULT_MASK_BLUR
    #: A1111 ``inpainting_mask_invert``.  Applied to the mask before compositing.
    mask_invert: bool = False
    control: ControlUnit | None = None

    @property
    def has_control(self) -> bool:
        return self.control is not None

    @property
    def has_init_image(self) -> bool:
        return self.init_image is not None

    @property
    def has_mask(self) -> bool:
        return self.mask is not None


@dataclasses.dataclass(frozen=True)
class SchedulerSpec:
    """Which diffusers scheduler class to build, and with what flags.

    ``key`` is the diffusers class name without the ``Scheduler`` suffix, e.g.
    ``"DPMSolverMultistep"``.  Keeping this as data (instead of importing
    diffusers here) is what makes the mapping table testable offline.
    """

    key: str
    use_karras_sigmas: bool = False
    fallback: bool = False

    @property
    def class_name(self) -> str:
        return f"{self.key}Scheduler"


# ---------------------------------------------------------------------------
# Scalar coercion
# ---------------------------------------------------------------------------


def _as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_float(value: Any, default: float, field: str) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise PayloadError(f"{field} must be a number, got {value!r}") from exc


def _as_int(value: Any, default: int, field: str) -> int:
    if value is None or value == "":
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise PayloadError(f"{field} must be an integer, got {value!r}") from exc


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _as_bool(value: Any, field: str) -> bool:
    """Coerce an A1111 boolean that may arrive as a JSON bool, int or string."""
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise PayloadError(f"{field} must be a boolean, got {value!r}")


def _size(value: Any, default: int, field: str) -> int:
    """Return a generation dimension rounded down to a multiple of 8."""
    size = _as_int(value, default, field)
    size = max(size, _MIN_SIZE)
    return (size // _SIZE_STEP) * _SIZE_STEP


def _unit_interval(value: Any, default: float, field: str) -> float:
    return _clamp(_as_float(value, default, field), 0.0, 1.0)


def _strip_hash(name: str) -> str:
    return _HASH_SUFFIX.sub("", name).strip()


def decode_image(value: Any, field: str) -> bytes | None:
    """Decode a base64 image, tolerating a ``data:image/png;base64,`` prefix.

    Public because both the ControlNet payload and
    :mod:`spz_ctl.interrogate` accept images in exactly this shape; returning
    the raw bytes keeps the caller free to choose PNG/JPEG and Pillow mode.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise PayloadError(f"{field} must be a base64 string or null")
    text = value.strip()
    if not text:
        return None
    if text[:5].lower() == "data:":
        _, separator, text = text.partition(",")
        if not separator:
            raise PayloadError(f"{field} has a data: prefix but no comma")
        text = text.strip()
        if not text:
            return None
    # Some clients wrap base64; whitespace is not significant.
    text = "".join(text.split())
    text += "=" * (-len(text) % 4)
    try:
        raw = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise PayloadError(f"{field} is not valid base64: {exc}") from exc
    return raw or None


def _first_unit(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``alwayson_scripts.controlnet.args[0]`` when it is an object."""
    scripts = payload.get("alwayson_scripts")
    if not isinstance(scripts, dict):
        return None
    controlnet = scripts.get("controlnet")
    if not isinstance(controlnet, dict):
        return None
    args = controlnet.get("args")
    if isinstance(args, dict):
        # A few clients send a single unit object instead of a list.
        return args
    if not isinstance(args, list) or not args:
        return None
    first = args[0]
    return first if isinstance(first, dict) else None


def _parse_control(payload: dict[str, Any]) -> ControlUnit | None:
    """Parse unit 0; return ``None`` when it is absent, disabled or imageless.

    Preprocessors are not consulted: ``module`` is ignored by design because
    the image is already the depth map we want.  A truthy ``enabled`` flag and
    a decodable ``image`` are the only requirements.
    """
    unit = _first_unit(payload)
    if unit is None:
        return None
    enabled = unit.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("", "0", "false", "no", "off")
    if not enabled:
        return None
    image = decode_image(unit.get("image"), "alwayson_scripts.controlnet.args[0].image")
    if image is None:
        return None

    model_raw = unit.get("model")
    model = _strip_hash(_as_text(model_raw)) if model_raw is not None else ""
    if model.lower() in _NO_MODEL:
        model = ""

    weight = _as_float(unit.get("weight"), 1.0, "controlnet.weight")
    start = _unit_interval(
        unit.get("guidance_start", unit.get("starting_control_step")),
        0.0,
        "controlnet.guidance_start",
    )
    end = _unit_interval(
        unit.get("guidance_end", unit.get("ending_control_step")),
        1.0,
        "controlnet.guidance_end",
    )
    if end < start:
        raise PayloadError(
            "controlnet.guidance_end must be >= guidance_start "
            f"(got {end} < {start})"
        )
    return ControlUnit(
        image_bytes=image,
        model=model or None,
        weight=weight,
        guidance_start=start,
        guidance_end=end,
    )


# ---------------------------------------------------------------------------
# Scheduler / sampler mapping
# ---------------------------------------------------------------------------

_SAMPLER_KEYS = {
    "dpm++ 2m": "DPMSolverMultistep",
    "euler a": "EulerAncestralDiscrete",
    "euler ancestral": "EulerAncestralDiscrete",
    "euler": "EulerDiscrete",
    "unipc": "UniPC",
    "ddim": "DDIM",
}


def _normalise_sampler(name: Any) -> tuple[str, bool]:
    """Return ``(canonical_name, karras_requested)``.

    A trailing ``Karras`` is a scheduler choice, not a sampler: Forge exposes
    ``"DPM++ 2M Karras"`` as a sampler in some UIs, so it is accepted here too.
    """
    text = _SPACE.sub(" ", _as_text(name)).strip().lower()
    karras = "karras" in text
    if karras:
        text = _SPACE.sub(" ", text.replace("karras", " ")).strip(" -_")
    return text, karras


def resolve_sampler(
    sampler_name: Any, scheduler_name: Any = DEFAULT_SCHEDULER
) -> SchedulerSpec:
    """Map an A1111 sampler/scheduler pair onto a diffusers scheduler.

    Supported pairs (the ones the CLI and the A1111 UI actually send):

    ======================  =====================================
    sampler                 diffusers scheduler
    ======================  =====================================
    ``DPM++ 2M``            ``DPMSolverMultistepScheduler``
    ``Euler a``             ``EulerAncestralDiscreteScheduler``
    ``Euler``               ``EulerDiscreteScheduler``
    ``UniPC``               ``UniPCMultistepScheduler``
    ``DDIM``                ``DDIMScheduler``
    anything else           DPM++ 2M + Karras (with a warning)
    ======================  =====================================

    ``use_karras_sigmas`` is set when either field mentions Karras; a sampler
    the service does not know is replaced by the DPM++ 2M/Karras fallback and
    :attr:`SchedulerSpec.fallback` is ``True`` so the caller can log it.  An
    unknown *scheduler* on a known sampler is not a fallback: the sampler still
    maps, Karras is simply not requested (e.g. ``"Automatic"``, ``"Normal"``).
    """
    canonical, sampler_karras = _normalise_sampler(sampler_name)
    scheduler_text = _SPACE.sub(" ", _as_text(scheduler_name)).strip().lower()
    karras = sampler_karras or "karras" in scheduler_text

    key = _SAMPLER_KEYS.get(canonical)
    if key is None:
        _LOG.warning(
            "Unknown sampler %r (scheduler %r); falling back to DPM++ 2M/Karras",
            sampler_name,
            scheduler_name,
        )
        return SchedulerSpec(
            key="DPMSolverMultistep", use_karras_sigmas=True, fallback=True
        )
    if key == "DPMSolverMultistep":
        return SchedulerSpec(key=key, use_karras_sigmas=karras)
    # Karras sigmas are meaningful for the multistep solvers; for the rest the
    # scheduler choice is ignored, matching how A1111 treats it.
    return SchedulerSpec(key=key, use_karras_sigmas=False)


# ---------------------------------------------------------------------------
# Public parsing entry point
# ---------------------------------------------------------------------------


def parse_request(
    payload: Any, *, mode: str = "txt2img", default_denoise: float = DEFAULT_DENOISE
) -> RequestSpec:
    """Turn a JSON body into a :class:`RequestSpec`.

    Parameters
    ----------
    payload:
        Decoded JSON object from ``POST /sdapi/v1/txt2img`` or ``img2img``.
    mode:
        ``"txt2img"`` or ``"img2img"``.  It decides whether ``init_images`` is
        required, not what the payload says: the route is authoritative.
    default_denoise:
        ``denoising_strength`` used for img2img when the client omits it.

    Raises
    ------
    PayloadError
        For a non-object body, a missing init image in img2img mode, an
        undecodable base64 image, or non-numeric scalar fields.
    """
    if not isinstance(payload, dict):
        raise PayloadError(
            f"request body must be a JSON object, got {type(payload).__name__}"
        )

    mode = str(mode).lower()
    if mode not in ("txt2img", "img2img"):
        raise PayloadError(f"mode must be 'txt2img' or 'img2img', got {mode!r}")

    # ``scheduler`` is the modern field (A1111 >= 1.9 / Forge); ``scheduler_name``
    # is accepted for older clients but only when the modern field is absent or
    # empty, so a client that sends both always wins with ``scheduler``.
    scheduler = payload.get("scheduler")
    if scheduler is None or str(scheduler).strip() == "":
        scheduler = payload.get("scheduler_name")
    if scheduler is None or str(scheduler).strip() == "":
        scheduler = DEFAULT_SCHEDULER

    steps = _as_int(payload.get("steps"), DEFAULT_STEPS, "steps")
    steps = int(_clamp(steps, 1, _MAX_STEPS))
    cfg = _clamp(_as_float(payload.get("cfg_scale"), DEFAULT_CFG, "cfg_scale"), 0.0, _MAX_CFG)

    seed = _as_int(payload.get("seed"), -1, "seed")
    # ``batch_size``/``n_iter`` are parsed so the response can echo them, but
    # the service is a single-worker, one-image backend: both are clamped to 1.
    batch_size = 1
    n_iter = 1

    init_image = None
    denoise = float(default_denoise)
    if mode == "img2img":
        init_images = payload.get("init_images")
        if not isinstance(init_images, list) or not init_images:
            raise PayloadError(
                "img2img requires init_images[0]; pass the base image the same "
                "way the A1111 API does"
            )
        init_image = decode_image(init_images[0], "init_images[0]")
        if init_image is None:
            raise PayloadError("init_images[0] is empty or null")
        denoise = _unit_interval(
            payload.get("denoising_strength"),
            default_denoise,
            "denoising_strength",
        )
        # A strength of 0 would ask diffusers for zero sampling steps; the
        # smallest meaningful value is one step.
        denoise = max(denoise, 1.0 / steps)

    # ``mask`` is only meaningful for img2img.  Accepting it without an init
    # image would silently return an unmasked txt2img result, which is exactly
    # the class of failure this service exists to avoid.
    mask = decode_image(payload.get("mask"), "mask")
    if mask is not None and init_image is None:
        raise PayloadError(
            "mask was supplied without init_images[0]; this service cannot "
            "inpaint a text-only request. Send the base image in "
            "init_images[0] (as the A1111 img2img API does) or omit mask."
        )
    mask_blur = int(
        _clamp(
            _as_int(payload.get("mask_blur"), DEFAULT_MASK_BLUR, "mask_blur"),
            0,
            _MAX_MASK_BLUR,
        )
    )
    mask_invert = _as_bool(
        payload.get("inpainting_mask_invert", False),
        "inpainting_mask_invert",
    )

    return RequestSpec(
        prompt=_as_text(payload.get("prompt")),
        negative_prompt=_as_text(payload.get("negative_prompt")),
        steps=steps,
        cfg_scale=cfg,
        seed=seed,
        width=_size(payload.get("width"), DEFAULT_SIZE, "width"),
        height=_size(payload.get("height"), DEFAULT_SIZE, "height"),
        sampler_name=_as_text(payload.get("sampler_name"), DEFAULT_SAMPLER)
        or DEFAULT_SAMPLER,
        scheduler_name=_as_text(scheduler, DEFAULT_SCHEDULER),
        batch_size=batch_size,
        n_iter=n_iter,
        mode=mode,
        init_image=init_image,
        denoising_strength=denoise,
        mask=mask,
        mask_blur=mask_blur,
        mask_invert=mask_invert,
        control=_parse_control(payload),
    )


def resolve_seed(seed: int) -> int:
    """Resolve ``-1`` (and any negative seed) to a recorded 32-bit value."""
    value = int(seed)
    if value < 0:
        return random.randrange(0, _SEED_LIMIT)
    return value % _SEED_LIMIT


# ---------------------------------------------------------------------------
# Response info
# ---------------------------------------------------------------------------


def controlnet_line(applied: AppliedControl) -> str:
    """A truthful A1111-style ``ControlNet 0`` description.

    This is the string the WebUI would have written into ``info``; unlike the
    broken Forge shim, it is only emitted when conditioning really ran.
    """
    return (
        "preprocessor: none (pre-rendered depth map), "
        f"model: {applied.model}, "
        f"weight: {applied.weight:.2f}, "
        f"starting control step: {applied.guidance_start:.2f}, "
        f"ending control step: {applied.guidance_end:.2f}, "
        "resize mode: crop and resize, "
        "pixel perfect: True, "
        "control mode: Balanced"
    )


def build_info(
    spec: RequestSpec,
    seed: int,
    applied: AppliedControl | None = None,
    *,
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Build the ``info`` object returned by txt2img/img2img.

    ``seed`` must be the resolved value (see :func:`resolve_seed`), never
    ``-1``.  ``applied`` describes ControlNet only when it was actually used;
    for a plain txt2img or an img2img fallback the ``ControlNet 0`` key is
    absent rather than fabricated.  A masked img2img request always gets
    ``extra_generation_params["Inpaint area"] = "post-composite (approximate)"``
    because that is what the pipeline did.
    """
    extra: dict[str, Any] = {}
    if applied is not None:
        extra["ControlNet 0"] = controlnet_line(applied)
    if spec.mask is not None:
        # This service has no latent inpainting path: it samples the whole
        # frame and composites the result through the feathered mask.  Say so,
        # so a client can tell this apart from Forge/A1111 true inpainting.
        extra["Inpaint area"] = "post-composite (approximate)"

    info: dict[str, Any] = {
        "seed": int(seed),
        "all_seeds": [int(seed)],
        "prompt": spec.prompt,
        "negative_prompt": spec.negative_prompt,
        "steps": int(spec.steps),
        "sampler_name": spec.sampler_name,
        "scheduler": spec.scheduler_name,
        "cfg_scale": float(spec.cfg_scale),
        "width": int(spec.width),
        "height": int(spec.height),
        "batch_size": int(spec.batch_size),
        "n_iter": int(spec.n_iter),
        "extra_generation_params": extra,
    }
    if spec.mode == "img2img":
        info["denoising_strength"] = float(spec.denoising_strength)
    if elapsed_s is not None:
        info["elapsed_s"] = round(float(elapsed_s), 3)
    return info


def info_json(info: dict[str, Any]) -> str:
    """Serialise ``info`` exactly as A1111 does (a JSON string, not an object)."""
    return json.dumps(info, ensure_ascii=False)
