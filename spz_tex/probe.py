"""Runtime check for whether the WebUI actually honours ControlNet.

Why this exists
---------------
A WebUI can advertise a depth ControlNet model, accept a ControlNet payload and
return HTTP 200 while never applying any conditioning.  A broken or incomplete
extension build, a unit that fails validation server-side, and a backend that
quietly ignores ``alwayson_scripts`` all look identical from the API: the
``ControlNet 0: ...`` infotext line is still written and the response is
otherwise normal.  An unknown model name, an unknown preprocessor name and even
a photometric inverse of the control image can all return ``200`` with a
byte-identical image.

Name-based checks cannot catch that.  ``/controlnet/model_list`` still lists a
model, ``/internal/sysinfo`` still shows the extension, and the generation
response looks fine.  Only a behavioural test does: feed two generations that
differ *only* in the control image and compare the outputs.  If a full
inversion of the conditioning image (black-to-white gradient vs
white-to-black) changes nothing, the conditioning is demonstrably inert.

Gradient, never black
---------------------
The probe always uses a full-range gradient (and its inverse), never a solid
black frame.  Black is a false negative on healthy servers: an all-black
control image drives Forge's ``controlnet.py`` into a
``unit_image_fg is None`` comparison that raises ``TypeError``, which Forge
swallows into a silent no-op.  A gradient exercises the conditioning across its
whole range, so a server that applies it cannot return a byte-identical image,
while the two frames still differ only in the control signal.

Cost
----
Two ``txt2img`` runs at 192 px, 3 steps and CFG 1.5; on a warm server that is
well under 3 seconds.  The result is memoised per ``(base_url, model)`` so a
multi-view run probes once.  :func:`clear_cache` resets it for tests.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .types import GenerationRequest

__all__ = ["ProbeResult", "clear_cache", "controlnet_active"]

#: Mean absolute difference (0..255, averaged over RGB channels) above which
#: two outputs are considered different.  Identical conditioning gives
#: byte-identical images on a seed-locked sampler; anything above this is well
#: outside GPU non-determinism.
_MEAN_ABS_DIFF_LIMIT = 1.0

#: Prompt for both probe generations.  Flat, material-like wording keeps the
#: sampler from inventing large structures that would swamp the control signal.
PROBE_PROMPT = "weathered painted metal, seamless game texture, flat lighting"

#: One probe result per ``(base_url, model)`` for the lifetime of the process.
_CACHE: dict[tuple[str, str], ProbeResult] = {}


@dataclass
class ProbeResult:
    """Outcome of one ControlNet liveness probe.

    Attributes
    ----------
    active:
        True when the control image measurably changed the generated image.
    reason:
        Human-readable explanation, safe to print (and used verbatim in
        warnings).
    seconds:
        Wall-clock cost of the two probe generations.  A cache hit reuses the
        original measurement and only flips :attr:`cached`, so this stays the
        cost of the probe rather than of the lookup.
    cached:
        True when this object came from :data:`_CACHE` instead of a new probe.
    """

    active: bool
    reason: str
    seconds: float
    cached: bool = False


def clear_cache() -> None:
    """Forget every memoised probe result (used by tests and re-probes)."""
    _CACHE.clear()


def _gradient_pair(size: int) -> tuple[Image.Image, Image.Image]:
    """Return a smooth vertical 0..255 ramp and its photometric inverse."""
    column = np.rint(np.linspace(0.0, 255.0, int(size), dtype=np.float64))
    ramp = np.tile(column[:, None], (1, int(size))).astype(np.uint8)
    return Image.fromarray(ramp, "L"), Image.fromarray(255 - ramp, "L")


def _mean_abs_diff(first: Image.Image, second: Image.Image) -> float:
    """Mean absolute RGB difference of two images on the 0..255 scale.

    Images of different sizes cannot be compared pixel-wise; returning
    ``inf`` marks them as unambiguously different (which is the honest
    reading: identical conditioning produced differently shaped outputs).
    """
    a = np.asarray(first.convert("RGB"), dtype=np.float64)
    b = np.asarray(second.convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).mean())


def _probe_request(image: Image.Image, *, model: str | None, size: int,
                   steps: int, cfg: float, seed: int) -> GenerationRequest:
    """Build one probe request; the control image is the only variable.

    ``pixel_perfect=True`` is not a request field: the payload builder always
    emits it for the single ControlNet unit, so both probe generations get the
    same unit settings apart from ``image``.
    """
    return GenerationRequest(
        prompt=PROBE_PROMPT,
        negative_prompt="",
        steps=int(steps),
        cfg_scale=float(cfg),
        sampler_name="DPM++ 2M",
        scheduler_name="Karras",
        seed=int(seed),
        width=int(size),
        height=int(size),
        controlnet_image=image,
        controlnet_model=model,
        controlnet_weight=1.0,
        controlnet_guidance_start=0.0,
        controlnet_guidance_end=1.0,
        label="probe",
    )


def controlnet_active(
    client: Any,
    *,
    model: str | None = None,
    size: int = 192,
    steps: int = 3,
    cfg: float = 1.5,
    seed: int = 1234,
) -> ProbeResult:
    """Return whether ``client``'s server actually applies ControlNet.

    Two cheap generations are sent with the same prompt, seed and dimensions;
    only the control image differs (a vertical gradient and its inverse).  A
    server that samples without ControlNet returns identical images, so a mean
    absolute difference at or below :data:`_MEAN_ABS_DIFF_LIMIT` means inert.

    The unknown-model-returns-200 tell is the reason a model-list or
    extension-list check is not used: a server that ignores units still lists
    its depth model, accepts a nonsense ``model`` name and answers 200, so
    behaviour is the only reliable signal.

    Never raises: transport or decoding failures come back as
    ``ProbeResult(False, "probe failed: ...", seconds)`` so callers can treat
    "cannot prove ControlNet works" the same as "ControlNet does not work".

    Parameters
    ----------
    client:
        Anything with ``generate(GenerationRequest) -> GenerationResult``,
        usually :class:`spz_tex.a1111.A1111Client`.  ``base_url`` is read when
        present and forms the cache key.
    model:
        ControlNet model name to use.  ``None`` lets the client auto-pick its
        depth model (the cache key then uses ``"<auto>"``).
    """
    started = time.perf_counter()
    base_url = str(getattr(client, "base_url", "") or "")
    key = (base_url, model or "<auto>")

    cached = _CACHE.get(key)
    if cached is not None:
        return dataclasses.replace(cached, cached=True)

    try:
        gradient, inverse = _gradient_pair(size)
        outputs: list[Image.Image] = []
        for image in (gradient, inverse):
            result = client.generate(
                _probe_request(
                    image,
                    model=model,
                    size=size,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                )
            )
            images = getattr(result, "images", None)
            if not images:
                raise RuntimeError("the server returned no image for the probe")
            outputs.append(images[0])
        diff = _mean_abs_diff(outputs[0], outputs[1])
    except Exception as exc:  # noqa: BLE001 - a probe must never abort a run
        result = ProbeResult(
            active=False,
            reason=f"probe failed: {exc}",
            seconds=time.perf_counter() - started,
        )
    else:
        active = diff > _MEAN_ABS_DIFF_LIMIT
        if active:
            reason = f"control image changed the output (mean abs diff {diff:.1f}/255)"
        elif np.isfinite(diff):
            reason = f"control image had no effect (mean abs diff {diff:.1f}/255)"
        else:
            reason = "control image produced a differently sized output"
        result = ProbeResult(
            active=active,
            reason=reason,
            seconds=time.perf_counter() - started,
        )

    _CACHE[key] = result
    return result
