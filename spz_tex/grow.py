"""Sequential ("growth") texturing: make the views autoregressive.

Why a plain multi-view sweep has seams
--------------------------------------
:func:`spz_tex.cli.run_texture` generates every camera **independently**.  No
view knows what the previous ones painted, so each one re-invents the material
from the prompt and the blend averages the disagreement.  On the shipped meshes
that shows up as ``seam_disagreement`` of 4-5 (see :mod:`bench.rubric`): the
chromaticity jump at a view boundary is several times the jump inside a view.

:mod:`spz_tex.refine` attacks the *leftover holes* after the sweep.  This module
attacks the *seams*: generation becomes sequential over the texture itself.

Growth loop
-----------
For view ``i`` (in the caller's order):

1. Render the mesh wearing the atlas accumulated so far from view ``i``'s
   camera (:func:`spz_tex.preview.render_textured`).
2. Build a mask of the pixels this camera sees whose atlas texel is still
   empty or low-confidence (:func:`view_hole_mask`).
3. If the mask is empty there is nothing to do: record ``mode="skip"`` and do
   not spend a generation.
4. If *nothing* has been painted yet (or this view sees essentially only
   unwritten surface) there is no material to continue: send the ordinary
   depth-ControlNet **txt2img** request (``mode="seed"``).
5. Otherwise send an **img2img** request whose ``init_image`` is the textured
   render and whose ``mask`` is the hole mask (``mode="grow"``), at a high
   denoising strength (default :data:`DEFAULT_DENOISE` = 0.92 — see below).
6. Bake the result **only into the gap texels**
   (``UvBaker.add(..., uv_mask=gap)``) so the already-painted surface keeps its
   multi-view average.

The invariant that makes this work: everything already textured is *visible in
the init image* and *masked out* of the repaint, so the model is forced to
continue the existing material instead of restarting it.  A solid black init
image or an empty/full-frame mask would break that invariant, so both are
rejected by :func:`build_grow_request` instead of being sent silently.

Measured defaults (2026-11-26)
------------------------------
Growth's denoising strength is **coupled** to
:mod:`spz_tex.payload`'s inpaint fill mode; neither number means anything alone.

* ``spz_ctl`` now composites through the mask (it has no latent inpaint), and
  :mod:`spz_tex.payload` sends ``inpainting_fill = 2`` (latent noise) because
  the init image's holes are the dark atlas background.  With the old
  ``fill = 1`` those holes bled darkness into the new material (barrel painted
  texels below 30 luma: 25% -> 83%).
* A denoise sweep taken under ``fill = 1`` measured ``0.30 -> 3.72``,
  ``0.40 -> 3.98``, ``0.45 -> 4.51``, ``0.55 -> 5.18`` against a 4.92
  baseline.  That sweep is what made 0.35 look correct — and it stopped being
  correct the moment the fill mode changed.
* Under ``fill = 2`` on Forge, 0.35 leaves the injected latent noise only 35%
  denoised: the result is **rainbow speckle** across most of the object.  At
  **0.92** the same loop produces coherent material.

Final re-measure (Forge, barrel, 6 views, style lock on, seam blend on):

============================  =========  ==========
metric                        sweep      grow @0.92
============================  =========  ==========
coverage                      0.8068     0.8078
seam_disagreement             0.5084     0.4443
edge energy (detail)          4.71       6.53
wall time                     24.3 s     37.9 s
============================  =========  ==========

So growth buys **detail**, not seams: regenerating each view at near-full
denoise avoids inheriting the sweep's blur, for roughly 50% more wall time.
It stays opt-in and experimental.

On ``spz_ctl`` (no latent inpaint) growth remains **not worth enabling**: the
backend samples the whole frame and composites through the mask, so it cannot
benefit from the latent-noise fill that makes this loop work.  Use Forge for
masked growth, or keep the plain sweep + seam blend.

Offline and deterministic
-------------------------
The loop needs nothing but ``client.generate(GenerationRequest)``; it never
imports :mod:`requests`.  No RNG is used and every camera, render and mask is a
pure function of its inputs, so the same inputs produce byte-identical atlases.

``GrowStep.seam_before`` is filled from :mod:`bench.rubric` when that module is
importable (its public ``seam_disagreement`` helper is used so no preview
renders are needed), and is ``None`` otherwise.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .artmask import art_subject_mask
from .camera import build_view, project_points
from .preview import render_textured
from .project import UvBaker
from .renderer import as_controlnet_depth, render_view
from .types import GenerationRequest, MeshData, UvLayout, ViewRender, ViewSpec

__all__ = [
    "GrowStep",
    "build_grow_request",
    "grow",
    "view_hole_mask",
]

#: img2img denoising strength for a growth step.
#:
#: This default is coupled to ``payload.py``'s inpaint fill mode and *must* be
#: read together with it.  Masked requests send ``inpainting_fill = 2`` (latent
#: noise), so the masked area starts as noise and has to be almost fully
#: denoised -- at 0.35 the noise survives and the texture comes out as rainbow
#: speckle (measured on Forge with this exact pipeline).  The earlier 0.30-0.40
#: sweet spot was measured against ``inpainting_fill = 1`` (original), which is
#: no longer what we send.
#:
#: Measured at 0.92 on the barrel against the seam-blended sweep: coverage
#: 0.8078 vs 0.8068, seam 0.444 vs 0.508, and edge energy 6.53 vs 4.71 (+39%),
#: i.e. growth buys *detail*, not seams, for about 50% more wall time.
DEFAULT_DENOISE = 0.92

#: A texel is low confidence when its positive weight is below this fraction
#: of the median *written* weight.  Same rule (and default) as
#: :data:`spz_tex.refine.LOW_CONFIDENCE_RATIO`, so "gap" means the same thing
#: in both loops.
DEFAULT_LOW_CONFIDENCE_RATIO = 0.15

#: A view whose visible surface is at least this fraction unwritten is seeded
#: with txt2img instead of grown: there is no material to continue.  (An
#: unseeded atlas is always seeded regardless of this number.)
SEED_HOLE_FRACTION = 0.995

#: Atlas / preview background used when rendering the accumulated texture and
#: when measuring seams.  Matches :data:`spz_tex.preview.DEFAULT_BACKGROUND`, so
#: holes in the init image have the same flat colour as the skybox.
BACKGROUND: tuple[int, int, int] = (28, 28, 28)

#: Relative depth tolerance of the visibility test, mirroring the baker.
_DEPTH_TOLERANCE = 0.02

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class GrowStep:
    """One entry of the sequential growth schedule.

    Attributes
    ----------
    index:
        1-based position in the caller's ``views`` list.
    view:
        The camera this step used.
    mode:
        ``"seed"`` (txt2img), ``"grow"`` (masked img2img) or ``"skip"`` (this
        view saw nothing new, so no request was sent).  The task's public
        contract names ``"seed"``/``"grow"``; ``"skip"`` is the explicit
        "nothing to do" outcome required for an empty hole mask.
    visible_gap:
        Fraction of this view's covered pixels whose atlas texel was empty or
        low-confidence *before* the step.  ``0.0`` means the whole visible
        surface was already painted (a skip).
    seam_before:
        ``bench.rubric``'s ``seam_disagreement`` ratio for the atlas as it was
        before this step, or ``None`` when the rubric is not importable (or
        nothing had been painted yet).
    seconds:
        Wall time of the step, including render, mask, generation and bake.
    """

    index: int
    view: ViewSpec
    mode: str
    visible_gap: float
    seam_before: float | None
    seconds: float


# ---------------------------------------------------------------------------
# Atlas gap state
# ---------------------------------------------------------------------------


def _atlas_gap_mask(
    baker: UvBaker, low_confidence_ratio: float = DEFAULT_LOW_CONFIDENCE_RATIO
) -> np.ndarray:
    """Return the empty + low-confidence texels as an ``(size, size)`` mask.

    A texel is a gap when it is UV-covered and either has ``weight == 0`` or
    has a positive weight below ``low_confidence_ratio * median(written)``.
    The threshold uses the median of *written* weights, exactly like
    :func:`spz_tex.refine.find_gaps`, so a nearly empty atlas cannot produce a
    zero threshold and report no low-confidence texels.
    """
    weight = baker.weight_map()
    covered = baker.uv_covered_mask()
    gap = covered & (weight <= 0.0)
    written = weight[covered & (weight > 0.0)]
    if written.size and float(low_confidence_ratio) > 0.0:
        threshold = float(low_confidence_ratio) * float(np.median(written))
        if threshold > 0.0:
            gap |= covered & (weight > 0.0) & (weight < threshold)
    return gap


def _sized_view(view: ViewSpec, res: int) -> ViewSpec:
    """Return ``view`` with a positive width/height, falling back to ``res``."""
    width = int(getattr(view, "width", 0) or 0)
    height = int(getattr(view, "height", 0) or 0)
    if width > 0 and height > 0:
        return view
    size = int(res)
    if size <= 0:
        raise ValueError(f"res must be positive, got {res}")
    rebuilt = build_view(
        eye=view.eye,
        target=view.target,
        up=view.up,
        fov_y_deg=view.fov_y_deg,
        near=view.near,
        far=view.far,
        width=size,
        height=size,
    )
    return rebuilt.with_label(view.label)


def _visible_texel_pixels(
    view: ViewSpec,
    render: ViewRender,
    positions: np.ndarray,
    tolerance: float = _DEPTH_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project positions and keep only the ones this camera actually sees.

    Applies the same three tests as :meth:`UvBaker.add`: in front of the
    camera, inside the image, and agreeing with the render's coverage/depth
    buffers.  Returns ``(keep, x_pixels, y_pixels)`` where ``keep`` is the
    boolean mask of visible positions and the pixel arrays are the floor-ed
    integer coordinates of *all* positions (valid only where ``keep``).
    """
    points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        empty = np.empty(0, dtype=bool)
        return empty, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    width, height = int(render.width), int(render.height)
    xy, depth = project_points(view, points)
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    depth = depth.astype(np.float64)

    eye = np.asarray(view.eye, dtype=np.float64).reshape(3)
    forward = np.asarray(view.target, dtype=np.float64).reshape(3) - eye
    forward /= max(float(np.linalg.norm(forward)), _TINY)
    along = (points - eye[None, :]) @ forward

    inside = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0.0)
        & (x < width)
        & (y >= 0.0)
        & (y < height)
        & (along > 0.0)
    )
    if not inside.any():
        return (
            np.zeros(points.shape[0], dtype=bool),
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.intp),
        )

    xi = np.clip(np.floor(x), 0.0, width - 1.0).astype(np.intp)
    yi = np.clip(np.floor(y), 0.0, height - 1.0).astype(np.intp)
    render_depth = np.asarray(render.depth, dtype=np.float64)[yi, xi]
    covered = np.asarray(render.covered, dtype=bool)[yi, xi]
    tol = float(tolerance) * np.maximum(render_depth, 0.05)
    keep = inside & covered & (np.abs(render_depth - depth) <= tol)
    return keep, xi, yi


def _visible_holes(
    baker: UvBaker,
    view: ViewSpec,
    render: ViewRender,
    *,
    low_confidence_ratio: float = DEFAULT_LOW_CONFIDENCE_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pixel_holes, atlas_gap_mask)`` for one camera.

    ``pixel_holes`` is an ``(H, W)`` bool mask of covered pixels whose
    projected atlas texel is a gap.  It is already clipped to
    ``render.covered``, so it can never contain skybox or occluded pixels.
    """
    gap = _atlas_gap_mask(baker, low_confidence_ratio)
    _indices, positions = baker.texel_positions(gap)
    covered = np.asarray(render.covered, dtype=bool)
    holes = np.zeros(covered.shape, dtype=bool)
    if positions.shape[0] == 0:
        return holes, gap

    tolerance = float(getattr(baker, "depth_tolerance", _DEPTH_TOLERANCE))
    keep, xi, yi = _visible_texel_pixels(view, render, positions, tolerance)
    if keep.any():
        holes[yi[keep], xi[keep]] = True
    holes &= covered
    return holes, gap


# ---------------------------------------------------------------------------
# Public: view hole mask
# ---------------------------------------------------------------------------


def view_hole_mask(
    baker: UvBaker,
    view: ViewSpec,
    render: ViewRender,
    *,
    low_confidence_ratio: float = DEFAULT_LOW_CONFIDENCE_RATIO,
) -> Image.Image:
    """White-on-black mask of the visible atlas holes for one camera.

    A pixel is white **iff** the camera sees it (``render.covered``, plus the
    same depth test the bake uses) **and** its corresponding atlas texel is
    empty or low-confidence.  Everything already painted stays black, which is
    what forces an inpaint to continue the existing material.

    Degenerate outcomes are intentional signals, not errors:

    * all-zero -> this view can add nothing; the caller records ``"skip"``;
    * white almost everywhere this view can project a texel (in practice:
      an atlas with nothing painted at all) -> nothing has been built yet;
      the caller records ``"seed"`` and uses txt2img.  The grappling
      silhouette band of a render can never be written (its facing weight is
      zero), so "all white" is detected from the atlas state and the
      :data:`SEED_HOLE_FRACTION` ratio, not by testing ``mask.all()``.  (A
      mask that is literally all white is still rejected by
      :func:`build_grow_request`, because that would mean a blank frame.)

    The returned image is ``L`` at the render's size.  It is not dilated: the
    payload builder's ``mask_blur`` softens the edge, and keeping the mask
    exact guarantees its ``True`` region is a subset of ``render.covered``.
    """
    holes, _gap = _visible_holes(
        baker, view, render, low_confidence_ratio=low_confidence_ratio
    )
    return Image.fromarray((holes.astype(np.uint8) * 255), "L")


# ---------------------------------------------------------------------------
# Public: request construction
# ---------------------------------------------------------------------------


def _as_mask_image(mask: object, size: tuple[int, int]) -> Image.Image:
    """Normalise a bool/ndarray/PIL mask to ``L`` at ``size``."""
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"mask size must be positive, got {size}")

    if isinstance(mask, Image.Image):
        image = mask.convert("L")
    else:
        array = np.asarray(mask)
        if array.ndim != 2:
            raise ValueError(f"mask must be (H, W), got {array.shape}")
        if array.dtype == bool:
            array = array.astype(np.uint8) * 255
        elif np.issubdtype(array.dtype, np.floating):
            scale = 255.0 if float(array.max(initial=0.0)) <= 1.0 else 1.0
            array = np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array, "L")

    if image.size != (width, height):
        image = image.resize((width, height), Image.NEAREST)
    return image


def build_grow_request(
    view: ViewSpec,
    render: ViewRender,
    current_render: Image.Image,
    hole_mask: object,
    base_request: GenerationRequest,
    *,
    denoise: float = DEFAULT_DENOISE,
) -> GenerationRequest:
    """Build the masked img2img request that continues the current texture.

    Parameters
    ----------
    view:
        Camera that produced ``render``.
    render:
        Geometry buffers of that camera; also the source of the depth
        ControlNet image.
    current_render:
        The mesh wearing the atlas accumulated so far, from the same camera
        (typically :func:`spz_tex.preview.render_textured`).  It is the
        img2img init image, so every already-textured pixel anchors the
        result.
    hole_mask:
        White-where-empty mask (:func:`view_hole_mask`).  Converted to ``L``
        and resized with nearest-neighbour if necessary.
    base_request:
        Prompt/steps/cfg/sampler/seed/ControlNet settings.  The img2img and
        label fields are overwritten.
    denoise:
        img2img denoising strength in ``(0, 1]``.  Default 0.92: masked pixels are
    seeded with latent noise (``inpainting_fill = 2``), so they have to be
    almost fully denoised; a low value leaves the noise in place.
        do not repaint.

    Raises
    ------
    ValueError
        For a fully black init image, an all-zero mask (no-op inpaint) or an
        all-white mask (nothing built yet - the caller must seed instead).
    """
    width, height = int(render.width), int(render.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"render has no pixels ({width}x{height})")

    strength = float(denoise)
    if not np.isfinite(strength) or not 0.0 < strength <= 1.0:
        raise ValueError(f"denoise must be in (0, 1], got {denoise}")

    if not isinstance(current_render, Image.Image):
        raise TypeError(
            f"current_render must be a PIL image, got {type(current_render)!r}"
        )
    init = current_render.convert("RGB")
    if init.size != (width, height):
        init = init.resize((width, height), Image.LANCZOS)
    if int(np.asarray(init).max(initial=0)) <= 8:
        raise ValueError(
            "init image is solid black; refusing to send it to img2img "
            "(there is no existing material for the model to continue)"
        )

    mask_image = _as_mask_image(hole_mask, (width, height))
    mask_array = np.asarray(mask_image) > 0
    if not mask_array.any():
        raise ValueError(
            "hole mask is empty: an all-black mask asks the backend to "
            "repaint nothing; skip the view instead"
        )
    if mask_array.all():
        raise ValueError(
            "hole mask is all white: nothing has been built yet, so there is "
            "nothing to continue; use a txt2img seed request instead"
        )

    return dataclasses.replace(
        base_request,
        width=width,
        height=height,
        init_image=init,
        denoising_strength=strength,
        controlnet_image=as_controlnet_depth(render),
        label=f"{view.label}_grow",
        mask=mask_image,
    )


def _build_seed_request(
    view: ViewSpec, render: ViewRender, base_request: GenerationRequest
) -> GenerationRequest:
    """Plain depth-ControlNet txt2img request for a first / mostly-new view."""
    width, height = int(render.width), int(render.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"render has no pixels ({width}x{height})")
    return dataclasses.replace(
        base_request,
        width=width,
        height=height,
        init_image=None,
        mask=None,
        denoising_strength=1.0,
        controlnet_image=as_controlnet_depth(render),
        label=f"{view.label}_seed",
    )


# ---------------------------------------------------------------------------
# Optional seam measurement
# ---------------------------------------------------------------------------


def _seam_ratio(baker: UvBaker) -> float | None:
    """``bench.rubric``'s seam ratio for the current atlas, or ``None``.

    The public ``seam_disagreement`` helper is used directly so measuring
    ``seam_before`` does not pay for the rubric's preview orbit renders.  Any
    import error (the benchmark is not installed with the package) or shape
    problem degrades to ``None`` instead of breaking a generation run.
    """
    if not np.any(baker.weight_map() > 0.0):
        return None
    try:  # optional, repo-local benchmark
        from bench.rubric import seam_disagreement  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - bench is optional at runtime
        return None
    try:
        atlas = baker.result(background=BACKGROUND, dilate_px=0)
        dominant = np.asarray(baker.dominant_view_map(), dtype=np.int64)
        written = np.asarray(baker.weight_map(), dtype=np.float32) > 0.0
        return float(seam_disagreement(atlas, dominant, written)["ratio"])
    except Exception:  # noqa: BLE001 - measurement must never stop growth
        return None


# ---------------------------------------------------------------------------
# Public: growth loop
# ---------------------------------------------------------------------------


def grow(
    mesh: MeshData,
    layout: UvLayout,
    client: object,
    base_request: GenerationRequest,
    views: list[ViewSpec] | tuple[ViewSpec, ...],
    *,
    denoise: float = DEFAULT_DENOISE,
    res: int = 1024,
    low_confidence_ratio: float = DEFAULT_LOW_CONFIDENCE_RATIO,
    atlas: int = 2048,
    harmonize: bool = False,
    progress: Callable[[GrowStep], None] | None = None,
) -> tuple[UvBaker, list[GrowStep]]:
    """Texture ``mesh`` by growing one view at a time over the atlas.

    Parameters
    ----------
    mesh, layout:
        Geometry and UV layout to bake into.
    client:
        Anything with ``generate(GenerationRequest) -> GenerationResult``.
        Only ``result.images[0]`` is consumed.
    base_request:
        Shared prompt/steps/cfg/sampler/seed/ControlNet settings.  The
        per-view width/height, init image, mask, denoise and label are
        overwritten by this module.
    views:
        Cameras in growth order.  View 1 normally becomes the seed; later
        views either grow, seed (nothing to continue) or skip (nothing to
        fill).
    denoise:
        img2img denoising strength for growth steps.  Default
        :data:`DEFAULT_DENOISE` (0.92).
    res:
        Fallback render/generation resolution for a camera whose
        ``width``/``height`` are unset.  Normally the views already carry the
        resolution they were planned at and this value is unused.
    low_confidence_ratio:
        Threshold used to call a written texel low-confidence, relative to
        the median written weight.  Default
        :data:`DEFAULT_LOW_CONFIDENCE_RATIO`.
    atlas:
        Atlas edge length in texels.  An extension to the task's required
        signature (which did not name the atlas); equivalent to the CLI's
        ``--atlas`` and defaults to 2048.
    harmonize:
        Match each generated view to the atlas accumulated so far before baking
        it (see :meth:`spz_tex.project.UvBaker.add`).  Off by default: it did
        not move the measured seam/chroma metrics on its own.
    progress:
        Optional callable invoked once per view with its :class:`GrowStep`,
        including skips.

    Returns
    -------
    ``(baker, steps)``
        The accumulated baker (call ``baker.result()`` for the atlas) and one
        record per input view.  The baker is updated in place, and views are
        processed strictly in the given order - that order is what makes the
        texture autoregressive.
    """
    atlas_size = int(atlas)
    if atlas_size < 4:
        raise ValueError(f"atlas must be >= 4, got {atlas}")
    if int(res) <= 0:
        raise ValueError(f"res must be positive, got {res}")
    baker = UvBaker(mesh, layout, atlas_size)
    steps: list[GrowStep] = []
    strength = float(denoise)
    if not np.isfinite(strength) or not 0.0 < strength <= 1.0:
        raise ValueError(f"denoise must be in (0, 1], got {denoise}")

    for index, raw_view in enumerate(list(views), 1):
        started = time.perf_counter()
        view = _sized_view(raw_view, res)
        seam_before = _seam_ratio(baker)
        render = render_view(mesh, view)
        covered = np.asarray(render.covered, dtype=bool)
        covered_count = int(np.count_nonzero(covered))

        if covered_count == 0:
            record = GrowStep(
                index=index,
                view=view,
                mode="skip",
                visible_gap=0.0,
                seam_before=seam_before,
                seconds=time.perf_counter() - started,
            )
            steps.append(record)
            if progress is not None:
                progress(record)
            continue

        holes, gap = _visible_holes(
            baker, view, render, low_confidence_ratio=low_confidence_ratio
        )
        hole_count = int(np.count_nonzero(holes))
        visible_gap = float(hole_count) / float(covered_count)
        already_painted = bool(np.any(baker.weight_map() > 0.0))

        if hole_count == 0:
            record = GrowStep(
                index=index,
                view=view,
                mode="skip",
                visible_gap=0.0,
                seam_before=seam_before,
                seconds=time.perf_counter() - started,
            )
            steps.append(record)
            if progress is not None:
                progress(record)
            continue

        if not already_painted or visible_gap >= SEED_HOLE_FRACTION:
            mode = "seed"
            request = _build_seed_request(view, render, base_request)
            uv_mask: np.ndarray | None = None
        else:
            mode = "grow"
            current = baker.result(background=BACKGROUND, dilate_px=5)
            # ``render_textured`` takes mesh, atlas, layout, view.
            current = render_textured(mesh, current, layout, view)
            request = build_grow_request(
                view,
                render,
                current,
                holes,
                base_request,
                denoise=strength,
            )
            uv_mask = gap

        result = client.generate(request)  # type: ignore[attr-defined]
        images = getattr(result, "images", None)
        if not images:
            raise RuntimeError(
                f"the backend returned no image for growth step {index} "
                f"({view.label}, mode={mode})"
            )
        art = images[0]

        # The seed pass is the one view without an existing material to
        # inherit, so it needs the same backdrop rejection the CLI uses.  A
        # growth pass is already limited to the hole texels; the mask costs
        # nothing there and keeps drifted conditioning lavender out too.
        subject = art_subject_mask(art)
        baker.add(
            view,
            render,
            art,
            2.0,
            art_mask=subject,
            uv_mask=uv_mask,
            harmonize=harmonize,
        )

        record = GrowStep(
            index=index,
            view=view,
            mode=mode,
            visible_gap=visible_gap,
            seam_before=seam_before,
            seconds=time.perf_counter() - started,
        )
        steps.append(record)
        if progress is not None:
            progress(record)

    return baker, steps
