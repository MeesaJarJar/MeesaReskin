"""Build Stable Diffusion WebUI (A1111 / Forge) API payloads.

This module is a pure, network-free port of StableProjectorz's
``SD_Generate_PayloadMaker`` + ``SD_JSON_Payloads`` (upstream:
``Assets/_gm/Features/StableDiffusion/``).  Field
names and semantics follow that reference exactly, except where the live Forge
API differs (noted inline).

Scheduler field
---------------
A1111 >= 1.9 and Forge accept a top-level ``scheduler`` string.  The OpenAPI
schema served by the local Forge instance (``/openapi.json``,
``StableDiffusionProcessingTxt2Img``) lists ``scheduler`` and has **no**
``scheduler_name`` property, so ``scheduler`` is what we send.  Sending
``scheduler_name`` would simply be ignored, silently changing the schedule.

ControlNet
----------
A single depth unit is emitted as::

    {"alwayson_scripts": {"controlnet": {"args": [unit]}}}

The unit uses ``module = "None"`` because the caller already rendered an 8-bit
linear depth map; no preprocessor should run on it.  The capitalisation is
load-bearing: the extension's preprocessor registry is keyed ``"None"``, so the
lower-case spelling resolves to *no* registry entry, leaves the resolved
preprocessor as ``None``, and makes ControlNet raise (and Forge swallow) inside
``bound_check_params``.  Numeric enums are sent
(``resize_mode = 1``, ``control_mode = 0``) because both the A1111 and Forge
pydantic models declare them as integers; the UI strings used by
StableProjectorz ("Crop and Resize", "Balanced") are also accepted by some
builds but the integers are unambiguous.

IP-Adapter
----------
sd-webui-controlnet also exposes IP-Adapter as a *module*, so a reference image
is just a second unit in the same ``args`` list.  IP-Adapter is optional: pass
``ip_adapter=None`` (the default) and the payload is byte-identical to the
single-unit form above.  When a unit is requested, the caller must also supply
the module names the server advertises (``ip_adapter["server_modules"]``,
typically read from ``/controlnet/module_list``): this module stays
network-free and refuses to invent a module a server may not have.  A missing
or unlisted module raises :class:`ValueError` whose message says to omit
``ip_adapter``.

Inpainting
----------
``build_img2img_payload`` becomes an inpainting body only when
``GenerationRequest.mask`` is set: it then adds the base64 ``mask`` plus A1111's
``mask_blur`` / ``inpainting_fill`` / ``inpaint_full_res`` /
``inpaint_full_res_padding`` / ``inpainting_mask_invert`` keys.  With no mask
none of those keys exist, so plain img2img payloads are unchanged.

``inpainting_fill`` is **2 (latent noise)**, not 1 (original).  Measured reason
(2026-11-26, ``spz_ctl`` on the barrel and bag): growth's img2img init image is
the accumulated atlas rendered from the target camera, and every hole in it is
the dark ``#1c1c1c`` atlas background.  With ``fill = 1`` the sampler treats
those pixels as real material and continues the darkness into the new texels;
the result scored worse than an independent sweep (barrel ``seam_disagreement``
5.18 at denoise 0.55 vs 4.92 baseline, bag 7.54 vs 6.09).  ``fill = 2``
initialises the masked latent with noise, so the masked region is generated
from the prompt while the unmasked region still provides the material context.
That is also why :data:`spz_tex.grow.DEFAULT_DENOISE` is 0.92, not the 0.35 that
was measured *before* the fill mode changed: noise-injected pixels have to be
almost fully denoised, and 0.35 leaves them as visible speckle.  The pair
(``fill = 2``, ``denoise ~0.9``) is one decision, not two.
"""

from __future__ import annotations

import base64
import copy
import io
from typing import Any

from PIL import Image

from .types import GenerationRequest

__all__ = [
    "DEFAULT_IPADAPTER_MODULE",
    "apply_distilled_cfg",
    "build_img2img_payload",
    "build_txt2img_payload",
    "controlnet_unit",
    "image_to_b64",
    "ipadapter_unit",
]

#: ControlNet ``resize_mode`` enum: 0 = Just Resize, 1 = Crop and Resize,
#: 2 = Resize and Fill (inner fit).
RESIZE_MODE_CROP_AND_RESIZE = 1

#: ControlNet ``control_mode`` enum: 0 = Balanced, 1 = Prompt Important,
#: 2 = ControlNet Important.
CONTROL_MODE_BALANCED = 0

#: A1111 ``mask_blur`` used for inpainting requests: softens the hard UV/world
#: mask edge just enough that the inpaint does not leave a visible seam.
MASK_BLUR = 4

#: A1111 ``inpainting_fill`` enum: 0 = fill, 1 = original, 2 = latent noise,
#: 3 = latent nothing.  ``latent noise`` is what hole filling needs: the init
#: image's holes are the dark atlas background, and ``original`` would continue
#: that darkness into the new material (see the module docstring).
INPAINTING_FILL_LATENT_NOISE = 2

#: Padding (pixels) around the masked crop when ``inpaint_full_res`` is on.
INPAINT_FULL_RES_PADDING = 32

#: Default sd-webui-controlnet IP-Adapter module.  A caller may override it,
#: but it still has to appear in the server's advertised module list.
DEFAULT_IPADAPTER_MODULE = "CLIP-ViT-bigG (IPAdapter)"


def image_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image as base64 **without** a ``data:`` URI prefix.

    Parameters
    ----------
    img:
        Source image.  Alpha channels are preserved for PNG; for JPEG the
        image is flattened to RGB first so ``img.save`` cannot fail.
    fmt:
        Pillow format name, e.g. ``"PNG"`` or ``"JPEG"``.  The format is not
        inferred from any filename because images are usually in memory.

    Returns
    -------
    str
        ASCII base64 of the encoded bytes, ready for
        ``alwayson_scripts.controlnet.args[0].image`` or ``init_images[0]``.
    """
    fmt = fmt.upper()
    converted = img
    if fmt in ("JPG", "JPEG") and img.mode not in ("RGB", "L"):
        converted = img.convert("RGB")
    buffer = io.BytesIO()
    converted.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def controlnet_unit(req: GenerationRequest) -> dict[str, Any]:
    """Return one sd-webui-controlnet ``args`` entry.

    The key order mirrors StableProjectorz's ``ControlNetUnit_NetworkArgs``
    (``enabled``, ``module``, ``model``, ``weight``, ``image``, ...), which is
    also the order the extension's own examples use.

    ``processor_res`` / ``threshold_a`` / ``threshold_b`` are deliberately
    omitted: we always send a pre-rendered depth map with ``module = "None"``,
    so they would be ignored.  ``pixel_perfect`` is still meaningful because it
    keeps the unit's internal resolution matched to the generation size instead
    of the legacy 64-pixel multiple.

    The ``image`` key is omitted entirely when
    ``req.controlnet_image is None``; some servers 422 on ``"image": null``.
    Likewise ``model`` falls back to ``"None"`` when the request does not name
    one; :meth:`spz_tex.a1111.A1111Client.generate` always substitutes a real
    model name before sending.
    """
    unit: dict[str, Any] = {
        "enabled": True,
        # Registry key, capital N: "none" is not a registered preprocessor.
        "module": "None",
        "model": req.controlnet_model or "None",
        "weight": float(req.controlnet_weight),
    }
    if req.controlnet_image is not None:
        unit["image"] = image_to_b64(req.controlnet_image)
    unit["resize_mode"] = RESIZE_MODE_CROP_AND_RESIZE
    unit["low_vram"] = False
    unit["guidance_start"] = float(req.controlnet_guidance_start)
    unit["guidance_end"] = float(req.controlnet_guidance_end)
    unit["pixel_perfect"] = True
    unit["control_mode"] = CONTROL_MODE_BALANCED
    unit["hr_option"] = "Both"
    return unit


def _module_names(values: Any) -> list[str]:
    """Normalise a server module listing into a list of strings."""
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    return [str(value) for value in values]


def ipadapter_unit(
    ip_adapter: dict[str, Any], *, server_modules: Any = None
) -> dict[str, Any]:
    """Build one sd-webui-controlnet IP-Adapter ``args`` entry.

    Parameters
    ----------
    ip_adapter:
        ``{"image": PIL.Image, "weight": 0.6, "model": str | None,
        "module": "CLIP-ViT-bigG (IPAdapter)"}``.  ``image`` is required;
        ``weight`` defaults to 0.6, ``module`` to
        :data:`DEFAULT_IPADAPTER_MODULE` and ``model`` is only sent when set.
        An optional ``server_modules`` / ``available_modules`` / ``modules``
        key may carry the module list instead of the ``server_modules``
        argument; that is convenient for offline tests.
    server_modules:
        Names the connected server advertises (sd-webui-controlnet lists the
        IP-Adapter modules in ``/controlnet/module_list``).  This function
        performs no discovery of its own.

    Raises
    ------
    ValueError
        If no reference image is supplied, or if the requested ``module`` is
        not in ``server_modules``.  The message tells the caller to omit
        ``ip_adapter`` rather than send a unit the server cannot resolve.
    """
    image = ip_adapter.get("image")
    if image is None:
        raise ValueError("ip_adapter['image'] is required (a PIL reference image)")

    module = str(ip_adapter.get("module") or DEFAULT_IPADAPTER_MODULE)
    advertised = _module_names(
        server_modules
        if server_modules is not None
        else ip_adapter.get(
            "server_modules",
            ip_adapter.get("available_modules", ip_adapter.get("modules")),
        )
    )
    if not advertised:
        raise ValueError(
            f"Cannot verify IP-Adapter module {module!r}: no server module list "
            "was provided. Read the names from the server's "
            "/controlnet/module_list and pass them as "
            "ip_adapter['server_modules'], or omit ip_adapter entirely."
        )
    if module not in advertised:
        listing = ", ".join(repr(name) for name in advertised) or "<none>"
        raise ValueError(
            f"The server does not list IP-Adapter module {module!r}. "
            f"Available modules: {listing}. Omit ip_adapter, or install that "
            "IP-Adapter module in the WebUI and retry."
        )

    unit: dict[str, Any] = {
        "enabled": True,
        "module": module,
    }
    model = ip_adapter.get("model")
    if model:
        unit["model"] = str(model)
    unit["weight"] = float(ip_adapter.get("weight", 0.6))
    unit["image"] = image_to_b64(image)
    unit["resize_mode"] = RESIZE_MODE_CROP_AND_RESIZE
    unit["low_vram"] = False
    unit["guidance_start"] = 0.0
    unit["guidance_end"] = 1.0
    unit["pixel_perfect"] = False
    unit["control_mode"] = CONTROL_MODE_BALANCED
    unit["hr_option"] = "Both"
    return unit


def _controlnet_scripts(
    req: GenerationRequest, *, ip_adapter: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the ``alwayson_scripts`` block, or ``{}`` when inactive."""
    if req.controlnet_image is None:
        if ip_adapter is not None:
            raise ValueError(
                "ip_adapter requires a ControlNet image to sit alongside; "
                "set GenerationRequest.controlnet_image or omit ip_adapter"
            )
        return {}
    units: list[dict[str, Any]] = [controlnet_unit(req)]
    if ip_adapter is not None:
        units.append(ipadapter_unit(ip_adapter))
    return {"controlnet": {"args": units}}


def _base_payload(req: GenerationRequest) -> dict[str, Any]:
    """Fields shared by txt2img and img2img requests."""
    return {
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt,
        "steps": int(req.steps),
        "cfg_scale": float(req.cfg_scale),
        "sampler_name": req.sampler_name,
        # A1111 >= 1.9 / Forge: ``scheduler`` (not ``scheduler_name``).
        "scheduler": req.scheduler_name or "Automatic",
        "seed": int(req.seed),
        "width": int(req.width),
        "height": int(req.height),
        "batch_size": 1,
        "n_iter": 1,
        "send_images": True,
        "save_images": False,
        "do_not_save_grid": True,
    }


def build_txt2img_payload(
    req: GenerationRequest, *, ip_adapter: dict[str, Any] | None = None
) -> dict:
    """Build a ``POST /sdapi/v1/txt2img`` body.

    The returned dict is fresh on every call; ``req`` is never mutated.  To
    adapt Flux-family checkpoints, pass the result through
    :func:`apply_distilled_cfg` before sending.

    ``ip_adapter`` is optional and backward compatible: with the default
    ``None`` the payload is exactly the previous single-ControlNet-unit body.
    Pass the dict documented by :func:`ipadapter_unit` (including the server's
    advertised ``server_modules``) to append an IP-Adapter unit for a
    reference image.  A module the server does not list raises
    :class:`ValueError`.
    """
    payload = _base_payload(req)
    scripts = _controlnet_scripts(req, ip_adapter=ip_adapter)
    if scripts:
        payload["alwayson_scripts"] = scripts
    return payload


def build_img2img_payload(req: GenerationRequest) -> dict:
    """Build a ``POST /sdapi/v1/img2img`` body.

    Requires ``req.init_image``; the same single-unit ControlNet block as
    :func:`build_txt2img_payload` is reused.

    When ``req.mask`` is set the body becomes a true inpainting request: the
    mask is sent as a base64 PNG and A1111's inpainting controls are pinned to
    ``mask_blur = 4``, ``inpainting_fill = 2`` (latent noise: the init holes
    are dark atlas background, not material), ``inpaint_full_res = True``,
    ``inpaint_full_res_padding = 32`` and ``inpainting_mask_invert = False``.
    With ``mask is None`` none of those keys is emitted, so the payload stays
    byte-identical to the plain img2img body.

    Raises
    ------
    ValueError
        If ``req.init_image`` is ``None``.  ``img2img`` is meaningless without
        an initial image, so failing here is friendlier than a server 422.
    """
    if req.init_image is None:
        raise ValueError(
            "build_img2img_payload() requires GenerationRequest.init_image; "
            "use build_txt2img_payload() for text-only generation"
        )

    payload = _base_payload(req)
    payload["init_images"] = [image_to_b64(req.init_image)]
    payload["denoising_strength"] = float(req.denoising_strength)
    # Mirrors StableProjectorz's ``include_init_images = true``: the server
    # echoes the init image back in the response's ``info`` block.
    payload["include_init_images"] = True
    if req.mask is not None:
        payload["mask"] = image_to_b64(req.mask)
        payload["mask_blur"] = MASK_BLUR
        payload["inpainting_fill"] = INPAINTING_FILL_LATENT_NOISE
        payload["inpaint_full_res"] = True
        payload["inpaint_full_res_padding"] = INPAINT_FULL_RES_PADDING
        payload["inpainting_mask_invert"] = False
    scripts = _controlnet_scripts(req)
    if scripts:
        payload["alwayson_scripts"] = scripts
    return payload


def apply_distilled_cfg(payload: dict, checkpoint_name: str) -> dict:
    """Adapt a payload for guidance-distilled (Flux-family) checkpoints.

    Guidance-distilled models bake CFG into their weights and read a guidance
    value from a conditioning embedding instead.  Forge exposes that as
    ``distilled_cfg_scale``.  Sending the slider value as ``cfg_scale`` to such
    a model runs webui's real two-pass CFG (twice the time) *and* stacks
    guidance on guidance (burned-out colours).  So this port of
    StableProjectorz's ``SD_DistilledGuidance`` sets ``cfg_scale = 1.0`` (the
    value that disables the second pass) and moves the caller's CFG into
    ``distilled_cfg_scale``.

    Detection limitation
    --------------------
    Neither A1111 nor Forge report a model architecture under ``/sdapi/v1``, so
    this uses the **filename heuristic** the upstream implementation
    acknowledges: any checkpoint whose name contains ``"flux"``
    (case-insensitive) is treated as distilled.  That is a guess and can be
    wrong in both directions; upstream allows disabling it via a config flag.
    This function is opt-in, so callers that do not want the heuristic simply
    do not call it.

    Parameters
    ----------
    payload:
        A dict produced by :func:`build_txt2img_payload` or
        :func:`build_img2img_payload`.  It is **not** mutated.
    checkpoint_name:
        Loaded checkpoint name, e.g. from
        :meth:`spz_tex.a1111.A1111Client.current_checkpoint`.

    Returns
    -------
    dict
        A deep copy of ``payload``; for non-Flux checkpoints it is unchanged,
        for Flux checkpoints ``cfg_scale`` is ``1.0`` and
        ``distilled_cfg_scale`` holds the original CFG value.
    """
    result = copy.deepcopy(payload)
    if "flux" not in (checkpoint_name or "").lower():
        return result
    if "cfg_scale" in result:
        result["distilled_cfg_scale"] = float(result["cfg_scale"])
    result["cfg_scale"] = 1.0
    return result
