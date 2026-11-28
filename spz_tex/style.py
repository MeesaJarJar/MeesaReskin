"""Style locking for multi-view texture generation.

Each view is a separate diffusion call.  Sharing a prompt is not enough: if the
per-view text differs (even by a view label), Stable Diffusion re-invents the
material on every image and the projected atlas ends up patchy.  This module
keeps the *text* identical across views and supplies the group-seed convention
so the same material can reproduce from a different camera.

The positive prompt deliberately ignores ``view_label``: two views of the same
object must receive byte-identical conditioners for the material to match.
Views are distinguished only by their ControlNet depth image, never by text.
"""

from __future__ import annotations

import hashlib

__all__ = [
    "DEFAULT_MATERIAL_SPEC",
    "compose_prompt",
    "negative_for_consistency",
    "style_seed",
]

#: Material/lighting lock appended to every positive prompt.  Kept free of
#: per-view wording so the text is identical for every camera.
DEFAULT_MATERIAL_SPEC = (
    "consistent material, uniform lighting, no background scenery, matte surface"
)

#: Terms that suppress the scene SD likes to hallucinate around an isolated
#: object.  A backdrop/horizon projected onto a UV atlas becomes texture on the
#: model, which is exactly the failure mode the mask alone cannot fully catch.
_CONSISTENCY_NEGATIVES = (
    "background",
    "scenery",
    "horizon",
    "sky",
    "ground",
    "vignette",
    "frame",
    "border",
    "multiple objects",
)


def negative_for_consistency(extra: str = "") -> str:
    """Return the negative prompt that keeps generated art object-only.

    The fixed terms suppress scenery and framing; ``extra`` (for example a
    caller's usual quality negatives) is appended verbatim after them so
    existing prompt engineering is preserved.
    """
    terms = list(_CONSISTENCY_NEGATIVES)
    tail = (extra or "").strip()
    if tail:
        terms.append(tail)
    return ", ".join(terms)


def compose_prompt(
    prompt: str,
    style: str | None,
    *,
    spec: str = DEFAULT_MATERIAL_SPEC,
    view_label: str | None = None,
) -> tuple[str, str]:
    """Build the positive/negative prompt pair shared by every view.

    The positive prompt is ``"<prompt>, <style>, <spec>"``, skipping empty
    parts.  ``view_label`` is accepted for call-site convenience and
    **deliberately ignored**: including it would make each view's text unique
    and let SD vary the material between images.  The negative prompt comes
    from :func:`negative_for_consistency` and is likewise view-independent.

    Returns
    -------
    tuple[str, str]
        ``(positive, negative)``.
    """
    _ = view_label  # intentionally unused: text must be identical across views
    parts = [
        part.strip()
        for part in (prompt, style, spec)
        if isinstance(part, str) and part.strip()
    ]
    return ", ".join(parts), negative_for_consistency()


def style_seed(base_seed: int, index: int, *, jitter: bool = False) -> int:
    """Return the seed for one view under the group-seed convention.

    ``jitter=False`` (the default) returns ``base_seed`` unchanged, so every
    view shares one seed and the same material can repeat.  ``jitter=True``
    derives a stable per-view seed from ``(base_seed, index)``: the same pair
    always maps to the same seed, while different indices get different seeds
    for callers who want controlled variation.

    The derivation uses BLAKE2b rather than :func:`hash`, whose output is
    randomised per process and would make runs irreproducible.
    """
    base = int(base_seed)
    if not jitter:
        return base
    payload = f"{base}:{int(index)}".encode()
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, "big")
