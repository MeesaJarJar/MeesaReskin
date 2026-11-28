"""Honest post-composite approximation of A1111 inpainting.

Why this module exists
----------------------
:mod:`spz_tex.grow` and :mod:`spz_tex.refine` send an img2img request with a
``mask``.  Forge/A1111 treat that as a real latent inpaint: only the masked
region is noised and denoised, and ``inpainting_fill`` decides what the rest of
the latent is initialised with.  diffusers' plain img2img pipeline used by this
service has no equivalent: it denoises the **whole frame** and ignores any mask.

Silently ignoring the mask is worse than approximating it.  A growth step would
repaint the already-textured surface, so the "continue the material" invariant
would be gone and the result would look like an independent sweep.  This module
therefore composites the generated frame back through the mask:

    out = alpha * generated + (1 - alpha) * init

where ``alpha`` is the mask (``> 127`` is generated, else init) softened by a
Gaussian feather of ``mask_blur`` pixels (A1111's default 4).  Pixels far
outside the mask are therefore bit-identical to the init image, and the band
around the mask edge is a smooth ramp instead of a hard seam.

This is explicitly *not* true latent inpainting
-----------------------------------------------
Inside the mask the sampler still had to denoise the whole frame from a
full-image init, so the result depends on the init's content outside the mask
and cannot invent structure that needs more context than the frame carries.
It also cannot use ``inpainting_fill`` semantics (original / latent noise /
latent nothing): those are a property of the latent, not of the post-composite.
For masked production work the reference backend remains Forge/A1111.  The
response's ``info.extra_generation_params["Inpaint area"]`` says which behaviour
the client received (see :func:`spz_ctl.protocol.build_info`).

No torch, no diffusers: only Pillow, so the compositing rule is unit-testable on
any machine.
"""

from __future__ import annotations

import io

from PIL import Image, ImageFilter

from .protocol import RequestSpec

__all__ = ["MASK_BLUR", "composite_through_mask", "masked_result"]

#: Fallback feather radius when a request does not carry ``mask_blur``.
MASK_BLUR = 4


def _open_mask(raw: bytes, size: tuple[int, int]) -> Image.Image:
    """Decode mask bytes to an ``L`` image at ``size`` (nearest-neighbour)."""
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:  # Pillow raises many exception types
        raise ValueError(f"mask is not a decodable image: {exc}") from exc
    image = image.convert("L")
    if image.size != size:
        image = image.resize(size, Image.NEAREST)
    return image


def composite_through_mask(
    generated: Image.Image,
    init: Image.Image,
    mask: Image.Image,
    *,
    feather: int = MASK_BLUR,
    invert: bool = False,
) -> Image.Image:
    """Composite ``generated`` over ``init`` using a feathered mask.

    Parameters
    ----------
    generated:
        The sampler's output (converted to RGB).
    init:
        The original init image, at the same pixel size.
    mask:
        ``L`` image: bright where generated pixels should win.  Resized to the
        generated size with nearest-neighbour if necessary.
    feather:
        Gaussian blur radius in pixels.  ``0`` keeps the mask edge hard, which
        is what A1111 does when ``mask_blur = 0``.
    invert:
        Apply A1111's ``inpainting_mask_invert`` before compositing.

    Returns
    -------
    PIL.Image.Image
        New ``RGB`` image.  ``init`` is never modified.
    """
    if not isinstance(generated, Image.Image) or not isinstance(init, Image.Image):
        raise TypeError("generated and init must be PIL images")
    generated = generated.convert("RGB")
    init = init.convert("RGB")
    if init.size != generated.size:
        init = init.resize(generated.size, Image.LANCZOS)

    if not isinstance(mask, Image.Image):
        raise TypeError("mask must be a PIL image")
    alpha = mask.convert("L")
    if alpha.size != generated.size:
        alpha = alpha.resize(generated.size, Image.NEAREST)
    if invert:
        alpha = alpha.point(lambda value: 255 - value)
    radius = int(feather)
    if radius > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.composite(generated, init, alpha)


def masked_result(
    spec: RequestSpec,
    generated: Image.Image,
    init: Image.Image | None,
) -> tuple[Image.Image, bool]:
    """Apply the request's mask, if any, and report whether it was used.

    This is the single decision point the pipeline calls, so "unmasked request
    is unaffected" is a property of this function and not of a branch that can
    drift.  Returns ``(image, composited)``.
    """
    if spec.mask is None:
        return generated, False
    if init is None:
        # parse_request rejects this shape with a 422; this guard only protects
        # a caller that builds RequestSpec by hand.
        raise ValueError(
            "a masked request needs an init image; parse_request should have "
            "rejected this combination"
        )
    mask = _open_mask(spec.mask, generated.size)
    return (
        composite_through_mask(
            generated,
            init,
            mask,
            feather=int(spec.mask_blur),
            invert=bool(spec.mask_invert),
        ),
        True,
    )
