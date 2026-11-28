"""Detect the diffusion backdrop so it is never baked onto geometry.

Depth/normals conditioning images paint every uncovered pixel with a flat
neutral colour (``(128, 128, 255)``, see
:data:`spz_tex.renderer.NORMALS_BACKGROUND`).  An img2img/ControlNet pass does
not reproduce that colour faithfully: the generated art keeps a *drifted*
version of it (measured around ``(104, 104, 145)``) wherever the prompt did not
paint a subject.  Back-projecting the art blindly then stamps that lavender onto
the model, which is how 30 % of the shipped bag atlas ended up as backdrop.

:func:`art_subject_mask` answers the only question the baker needs: *is this
pixel the generated subject, or leftover conditioning backdrop?*  It combines
two robust tests because either one alone is easy to fool:

* Euclidean RGB distance from the known backdrop catches unmodified or
  lightly-tinted copies.
* A chroma test (``b > r + 25 and b > 110``) catches the drifted blue-violet
  variant, which is far outside any sane colour-distance radius but keeps the
  characteristic blue dominance of the normals backdrop.

A small binary erosion drops the anti-aliased fringe around the subject, whose
pixels are a blend of subject and backdrop and would otherwise be baked as a
thin lavender outline.  Everything is vectorised numpy; there is no scipy
dependency.
"""

from __future__ import annotations

import numpy as np

from .renderer import NORMALS_BACKGROUND

__all__ = ["DEFAULT_TOLERANCE", "art_subject_mask"]

#: Default Euclidean RGB distance from the backdrop that still counts as
#: "backdrop".  Covers palette/dithering noise and mild colour drift while
#: staying well below the distance between the backdrop and real leather, wood
#: or paint.
DEFAULT_TOLERANCE = 48.0

#: The drifted backdrop keeps a strong blue cast; these are the thresholds from
#: the lavender measurement in the shipped-art diagnosis (``b > r + 25`` and
#: ``b > 110``).  Kept as module constants so the test suite and any future
#: diagnostic agree with the baker.
_BLUE_DOMINANCE = 25.0
_BLUE_FLOOR = 110.0


def _as_rgb_float(art: object) -> np.ndarray:
    """Return ``art`` as an ``(H, W, 3)`` float64 array in 0..255 units."""
    if hasattr(art, "convert"):
        array = np.asarray(art.convert("RGB"))  # type: ignore[union-attr]
    else:
        array = np.asarray(art)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"art must be an RGB image, got shape {array.shape}")
    rgb = array[..., :3]
    if np.issubdtype(rgb.dtype, np.floating) and float(rgb.max(initial=0.0)) <= 1.5:
        # Accept normalised float images as well as the usual 0..255 arrays.
        return rgb.astype(np.float64) * 255.0
    return rgb.astype(np.float64)


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary erosion by a ``(2*px+1)`` square, in-place free and scipy-free.

    Out-of-frame neighbours are treated as subject (they do not erode), so a
    subject that runs into the frame edge is not shaved off by the border.
    """
    out = np.array(mask, dtype=bool, copy=True)
    for _ in range(int(px)):
        eroding = out.copy()
        # 4-connected plus diagonals, one shift at a time.  Slicing assignments
        # skip the border automatically, which is the "outside is subject"
        # rule described above.
        eroding[1:, :] &= out[:-1, :]
        eroding[:-1, :] &= out[1:, :]
        eroding[:, 1:] &= out[:, :-1]
        eroding[:, :-1] &= out[:, 1:]
        eroding[1:, 1:] &= out[:-1, :-1]
        eroding[1:, :-1] &= out[:-1, 1:]
        eroding[:-1, 1:] &= out[1:, :-1]
        eroding[:-1, :-1] &= out[1:, 1:]
        out = eroding
    return out


def art_subject_mask(
    art: object,
    background: tuple[int, int, int] = NORMALS_BACKGROUND,
    tol: float = DEFAULT_TOLERANCE,
    erode_px: int = 1,
) -> np.ndarray:
    """Return ``True`` where generated art is subject, ``False`` on backdrop.

    Parameters
    ----------
    art:
        Generated image (PIL image or ``(H, W, 3)`` array).  Converted to RGB.
    background:
        The backdrop colour the conditioning render used.  Defaults to
        :data:`spz_tex.renderer.NORMALS_BACKGROUND`, the same constant the
        renderer paints, so the two can never drift apart.
    tol:
        Euclidean RGB distance below which a pixel counts as backdrop.
    erode_px:
        Binary erosion radius in pixels (8-neighbourhood).  ``0`` disables it.

    Returns
    -------
    ``(H, W)`` bool array: ``True`` = write this pixel, ``False`` = backdrop.

    Notes
    -----
    The chroma test is deliberately independent of ``tol``.  A subject that is
    itself strongly blue (b > r + 25 and brighter than 110) is indistinguishable
    from the drifted backdrop by colour alone and will be masked; that is the
    accepted trade-off versus baking lavender over the model, and it only bites
    for genuinely blue-violet art.
    """
    rgb = _as_rgb_float(art)
    reference = np.asarray(background, dtype=np.float64).reshape(3)
    distance = np.linalg.norm(rgb - reference, axis=2)
    backdrop = distance <= float(tol)

    blue = rgb[..., 2]
    red = rgb[..., 0]
    drifted = (blue > red + _BLUE_DOMINANCE) & (blue > _BLUE_FLOOR)
    subject = ~(backdrop | drifted)

    if int(erode_px) > 0:
        subject = _erode(subject, int(erode_px))
    return subject
