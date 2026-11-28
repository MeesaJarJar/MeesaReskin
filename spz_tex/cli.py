"""Command-line front end for spz_tex.

``spz-tex MESH -p "prompt"`` runs the whole prompt-to-texture pipeline:

1. load the mesh, build its UV atlas layout and plan cameras around it
   (``--views N`` or ``--views auto``);
2. for every camera, render a linear depth map, ask a local A1111/Forge
   server for a depth-ControlNet image, and bake the result back into the
   mesh's UV atlas with facing weighting;
3. optionally run :func:`spz_tex.refine.refine` inpaint passes that aim new
   cameras at the atlas gaps and repaint only those texels;
4. resolve + dilate the atlas, export a textured GLB and/or OBJ, and write the
   optional preview sheet/GIF, derived PBR maps and per-UDIM side-cars.

Conditioning mode
-----------------
A server can list a ControlNet model and accept a ControlNet payload while
silently ignoring it (see :mod:`spz_tex.probe`).  ``--mode auto`` therefore
probes the backend with :func:`spz_tex.probe.controlnet_active` and falls back
to ``img2img`` seeded with the camera-space normals render when the control
image has no effect.
``--mode controlnet`` and ``--mode img2img`` skip that decision.

The reusable entry point is :func:`run_texture`, which returns a
:class:`RunResult`.  :func:`build_parser` and :func:`main` implement the
command line on top of it.  Tests inject a fake client into
:func:`run_texture`; nothing in this module performs network I/O unless a
server-backed :class:`~spz_tex.a1111.A1111Client` is actually needed.

Exit codes
----------
``0``
    Success.
``2``
    Bad input: unreadable mesh, missing UVs, unsupported UVs, invalid options.
``3``
    Backend failure: the WebUI is unreachable, ControlNet is missing or proved
    inert under ``--require-controlnet``, or a generation request was rejected.
``1``
    Anything else (an unexpected bug, or Ctrl-C).
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import numpy as np
from PIL import Image

from . import __version__
from . import grow as grow_mod
from . import preview as preview_mod
from .a1111 import A1111Client, A1111Error
from .aobake import apply_ao, bake_ao, upsample_ao
from .artmask import art_subject_mask
from .atlas_inpaint import (
    AtlasInpaintReport,
    build_atlas_mask,
    inpaint_atlas,
)
from .autoprompt import suggest_prompt
from .coverage import (
    coverage_report,
    estimate_coverage,
    plan_views,
    plan_views_adaptive,
)
from .geometry import (
    GeometryError,
    build_uv_layout,
    denormalize_vertices,
    derive_pbr_maps,
    export_glb,
    export_obj,
    export_pbr_maps,
    export_udim_files,
    save_texture,
)
from .ingest import IngestError, IngestReport, format_count, load_any
from .payload import DEFAULT_IPADAPTER_MODULE
from .probe import ProbeResult, controlnet_active
from .project import UvBaker
from .refine import RefinePass, refine
from .renderer import as_controlnet_depth, as_controlnet_normals, render_view
from .retopo import RetopoReport
from .retopo import retopo as retopo_mesh
from .style import compose_prompt, negative_for_consistency
from .types import GenerationRequest, MeshData, UvLayoutError

__all__ = [
    "DEFAULT_BACKGROUND",
    "DEFAULT_NEGATIVE",
    "RunResult",
    "UsageError",
    "ViewTiming",
    "build_parser",
    "main",
    "run_texture",
]

#: Sensible Stable Diffusion negative prompt shared by the CLI and the library
#: entry point.  Targets the failure modes of projected game textures: soft or
#: noisy output, baked-in text/watermarks and UV-seam artefacts.
DEFAULT_NEGATIVE = (
    "low quality, blurry, jpeg artifacts, watermark, text, signature, "
    "deformed, seam, stretched, "
    # Content guard. Object-centric prompts occasionally resolve to a human
    # body -- observed once on a quadruped's underside view, which then baked a
    # nude figure into the atlas. These terms suppress that class of drift.
    # Deliberately excludes "skin" and "face" so animal/pig materials still work.
    "person, human, human body, people, nude, naked, woman, man, portrait"
)

#: Atlas background shown where no camera saw the surface (8-bit sRGB).
DEFAULT_BACKGROUND = "#181818"

#: Extensions stripped from ``--output`` when the user names a file instead of
#: a stem (``-o hero.glb`` writes ``hero.glb``).
_OUTPUT_SUFFIXES = {".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx"}

_FORMATS = ("glb", "obj", "both")

#: Conditioning strategies accepted by ``--mode``.
_MODES = ("auto", "controlnet", "img2img")

#: Default ``img2img`` strength: enough to resample the normals render into
#: material, little enough to keep the silhouette the camera saw.
DEFAULT_DENOISE = 0.70

#: Default surface-area coverage the adaptive planner aims for (``--views auto``).
DEFAULT_TARGET_COVERAGE = 0.95

#: Default denoising strength for a refine pass; higher than the base sweep
#: because the pass is limited to gap texels anyway.
DEFAULT_REFINE_DENOISE = 0.75

#: Half-width of the seam-blend Poisson band, in atlas texels.  Three texels
#: measured best on the barrel and bag (0.8 s, interior bit-identical).
DEFAULT_SEAM_BAND = 3

#: Ambient-occlusion bake defaults.  512 px / strength 0.7 measured good but
#: costs ~11.6 s on the bag, so the feature stays opt-in.
DEFAULT_AO_RES = 512
DEFAULT_AO_STRENGTH = 0.7

#: Growth (--grow) denoising strength.  Growth is experimental; the default is
#: forced by `inpainting_fill = 2` (latent noise): masked pixels start as noise,
#: so a low strength leaves it there as speckle.  See
#: `spz_tex.grow.DEFAULT_DENOISE` for the measurement behind 0.92.
DEFAULT_GROW_DENOISE = grow_mod.DEFAULT_DENOISE

#: Surface samples used by the retopo texture transfer.  400k is the retopo
#: module's measured default for models normalised to a unit sphere.
DEFAULT_RETOPO_SAMPLES = 400_000

#: Minimum target the retopo module accepts; below it the quadric collapse has
#: no meaningful surface left to carry the texture.
MIN_RETOPO_FACES = 100

#: Atlas-inpaint denoising strength.  Deliberately below the module default
#: (0.9): masked hole texels start as the atlas background, and 0.6 keeps more
#: of the surrounding material's colour instead of fully repainting it.
DEFAULT_ATLAS_INPAINT_DENOISE = 0.6

#: Atlas-inpaint mask modes.  ``holes`` is the safe one (empty texels only);
#: ``all`` also repaints low-confidence texels and view seams.
_ATLAS_INPAINT_MODES = ("holes", "all")

#: Startup warning printed by ``--atlas-inpaint``; kept verbatim so the docs,
#: tests and the figure caption use the same sentence.
ATLAS_INPAINT_WARNING = (
    "atlas inpaint is experimental: it has no depth context and can paint "
    "scenery into large holes"
)

#: Preview contact sheet: four orbit views at 384 px keep the extra render
#: cheap even on a 2k atlas.
PREVIEW_VIEWS = 4
PREVIEW_RES = 384

#: Turntable GIF settings; 12 frames at 120 ms is a 1.4 s loop.
TURNTABLE_FRAMES = 12
TURNTABLE_RES = 384
TURNTABLE_DURATION_MS = 120

#: Weight for the optional IP-Adapter reference unit.  Lower than the depth
#: unit: the reference should steer material, not override geometry.
IP_ADAPTER_WEIGHT = 0.6

#: Explanation printed when the probe proves ControlNet is inert.  Kept as one
#: line so it reads well in a terminal and in a log.
CONTROLNET_INERT_MESSAGE = (
    "the server accepts but ignores ControlNet (probe: control image had no "
    "effect); falling back to img2img from the normals render. Install/enable "
    "a working sd-webui-controlnet to get depth conditioning."
)

#: Hint appended to the hard failure raised by ``--require-controlnet``.
_CONTROLNET_HINT = (
    "Install/enable a working sd-webui-controlnet to get depth conditioning."
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class UsageError(Exception):
    """Raised for invalid option combinations detected after parsing.

    ``main`` maps this to exit code 2, like argparse errors and mesh/UV
    problems.
    """


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class ViewTiming:
    """Per-camera timings and progress for one planned view."""

    index: int
    label: str
    render_s: float = 0.0
    generate_s: float = 0.0
    bake_s: float = 0.0
    coverage: float = 0.0
    image_path: Path | None = None
    depth_path: Path | None = None


@dataclass
class SeamStats:
    """What the post-bake seam blend did (see :meth:`UvBaker.finalize_seams`).

    ``applied`` is False when ``--no-seam-blend`` was passed; ``changed`` is
    False when there was no dominance boundary to relax (a single view, or an
    empty atlas).  ``boundary_texels`` is the 8-neighbour dominance boundary
    count measured *before* the relaxation.
    """

    applied: bool = False
    changed: bool = False
    boundary_texels: int = 0
    band_px: int = DEFAULT_SEAM_BAND
    seconds: float = 0.0


@dataclass
class AoStats:
    """Measured result of an ``--ao`` bake (all values are AO visibility)."""

    path: Path | None = None
    minimum: float = 1.0
    maximum: float = 1.0
    mean: float = 1.0
    seconds: float = 0.0


@dataclass
class RunResult:
    """Everything :func:`run_texture` produced, for both users and tests.

    ``texture`` is the in-memory atlas, so it stays available even when the
    work directory is cleaned up.  ``texture_path`` points into the work
    directory and is only valid while ``work_dir_kept`` is true.

    ``baker`` is the :class:`~spz_tex.project.UvBaker` that produced the atlas
    (``None`` for a dry run), plus seam/growth statistics.  Benchmarks no
    longer need to monkey-patch ``cli.UvBaker`` to reach it.
    """

    mesh_path: Path
    prompt: str
    seed: int
    seed_source: str
    views: list[ViewTiming]
    coverage: float
    estimated_coverage: float
    tile_count: int
    outputs: list[Path] = field(default_factory=list)
    depth_paths: list[Path] = field(default_factory=list)
    texture: Image.Image | None = None
    texture_path: Path | None = None
    work_dir: Path = Path("work")
    work_dir_kept: bool = False
    elapsed_s: float = 0.0
    dry_run: bool = False
    checkpoint: str | None = None
    controlnet_model: str | None = None
    mode: str = "controlnet"
    denoise: float = DEFAULT_DENOISE
    probe: ProbeResult | None = None
    format: str = "both"
    atlas_size: int = 2048
    effective_prompt: str = ""
    refine_passes: list[RefinePass] = field(default_factory=list)
    coverage_before_refine: float | None = None
    preview_path: Path | None = None
    gif_path: Path | None = None
    pbr_paths: list[Path] = field(default_factory=list)
    udim_paths: list[Path] = field(default_factory=list)
    baker: UvBaker | None = None
    grow_steps: list[grow_mod.GrowStep] = field(default_factory=list)
    seam: SeamStats | None = None
    ao: AoStats | None = None
    retopo: RetopoReport | None = None
    atlas_inpaint: AtlasInpaintReport | None = None
    texture_coverage_before_inpaint: float | None = None
    texture_coverage_after_inpaint: float | None = None
    auto_prompt_used: bool = False
    ingest: IngestReport | None = None

    @property
    def success(self) -> bool:
        """True when the run produced exports (or dry-run depth maps)."""
        return bool(self.outputs) if not self.dry_run else bool(self.depth_paths)

    @property
    def generate_seconds(self) -> float:
        return float(sum(view.generate_s for view in self.views))

    @property
    def bake_seconds(self) -> float:
        return float(sum(view.bake_s for view in self.views))


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------


def _parse_background(text: str) -> tuple[int, int, int]:
    """Parse ``#181818`` / ``181818`` / ``24,24,24`` into an RGB triple."""
    raw = str(text).strip()
    if not raw:
        raise ValueError("background colour is empty")
    if "," in raw:
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"background must be '#RRGGBB' or 'r,g,b', got {text!r}"
            )
        values = [int(part, 10) for part in parts]
    else:
        digits = raw.removeprefix("#")
        if len(digits) == 3:
            digits = "".join(char * 2 for char in digits)
        if len(digits) != 6:
            raise ValueError(
                f"background must be '#RRGGBB' or 'r,g,b', got {text!r}"
            )
        values = [int(digits[index : index + 2], 16) for index in (0, 2, 4)]
    if any(value < 0 or value > 255 for value in values):
        raise ValueError(f"background channel out of range in {text!r}")
    return int(values[0]), int(values[1]), int(values[2])


def parse_background(text: str) -> tuple[int, int, int]:
    """argparse ``type=`` wrapper around :func:`_parse_background`."""
    try:
        return _parse_background(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _views_value(text: str) -> int | str:
    """argparse ``type=`` for ``--views``: a positive integer or ``auto``."""
    raw = str(text).strip()
    if raw.lower() == "auto":
        return "auto"
    return _positive_int(raw)


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return value


def _non_negative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not np.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _unit_interval(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {value}")
    return value


def _opacity_threshold(text: str) -> float | None:
    """argparse ``type=`` for ``--splat-opacity-min``: ``none`` disables it."""
    raw = str(text).strip().lower()
    if raw in {"none", "off", "disable"}:
        return None
    return _unit_interval(raw)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``spz-tex`` argument parser.

    Kept as a function so tests can inspect defaults and overrides without
    invoking the pipeline.
    """
    parser = argparse.ArgumentParser(
        prog="spz-tex",
        description=(
            "Bake a Stable Diffusion prompt onto an arbitrary UV-mapped mesh. "
            "Depth maps are rendered from cameras around the model, sent to a "
            "local A1111/Forge server, then projected back into the mesh's UV "
            "atlas. With --mode auto a quick probe decides whether depth "
            "ControlNet is actually honoured, falling back to normals-seeded "
            "img2img when it is not."
        ),
        epilog=(
            'example: spz-tex barrel.obj -p "rusty metal barrel, game texture" '
            "--views 6 --res 1024 --atlas 2048"
        ),
    )
    parser.add_argument(
        "mesh",
        help=(
            "input mesh with UVs, a UV-less mesh, a point cloud or a gaussian "
            "splat (OBJ, GLB, PLY, STL, .splat, ...); it is never modified"
        ),
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default="",
        help=(
            "positive prompt describing the surface texture; omit it when "
            "--auto-prompt will caption the mesh"
        ),
    )
    parser.add_argument(
        "-n",
        "--negative",
        default=DEFAULT_NEGATIVE,
        help=f"negative prompt (default: {DEFAULT_NEGATIVE!r})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "output stem or directory: a value with no extension that is an "
            "existing directory or ends with a path separator receives "
            "<mesh stem>_textured inside it; anything else is the stem "
            "(-o hero.glb writes hero.glb); default: "
            "./out/<mesh stem>_textured"
        ),
    )
    parser.add_argument(
        "--format",
        default="both",
        choices=_FORMATS,
        help="export format: glb, obj or both (default: both)",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=_MODES,
        help=(
            "conditioning mode: auto probes the server and falls back to "
            "img2img when ControlNet is inert; controlnet always sends the "
            "depth unit; img2img always seeds from the normals render "
            "(default: auto)"
        ),
    )
    parser.add_argument(
        "--denoise",
        type=_unit_interval,
        default=DEFAULT_DENOISE,
        help=(
            "img2img denoising strength, used in img2img mode only "
            f"(default: {DEFAULT_DENOISE:.2f})"
        ),
    )
    parser.add_argument(
        "--views",
        type=_views_value,
        default=6,
        metavar="N|auto",
        help=(
            "number of cameras around the model, or 'auto' to plan them "
            "adaptively until --target-coverage is reached (default: 6)"
        ),
    )
    parser.add_argument(
        "--target-coverage",
        type=_unit_interval,
        default=DEFAULT_TARGET_COVERAGE,
        metavar="FRACTION",
        help=(
            "surface-area coverage --views auto aims for, in [0, 1] "
            f"(default: {DEFAULT_TARGET_COVERAGE:.2f})"
        ),
    )
    parser.add_argument(
        "--refine",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "gap-filling inpaint passes to run after the base sweep "
            "(default: 0, off)"
        ),
    )
    parser.add_argument(
        "--refine-denoise",
        type=_unit_interval,
        default=DEFAULT_REFINE_DENOISE,
        help=(
            "img2img denoising strength inside the refine mask "
            f"(default: {DEFAULT_REFINE_DENOISE:.2f})"
        ),
    )
    parser.add_argument(
        "--seam-blend",
        dest="seam_blend",
        action="store_true",
        default=True,
        help=(
            "relax the colour step at view boundaries after the final bake "
            "(default: on; measured -5.97 barrel / -5.73 bag seam_disagreement "
            "for ~0.8 s, interior unchanged)"
        ),
    )
    parser.add_argument(
        "--no-seam-blend",
        dest="seam_blend",
        action="store_false",
        help="disable the post-bake seam blend",
    )
    parser.add_argument(
        "--seam-band",
        type=_non_negative_int,
        default=DEFAULT_SEAM_BAND,
        metavar="PX",
        help=(
            "half-width in atlas texels of the seam-blend band "
            f"(default: {DEFAULT_SEAM_BAND})"
        ),
    )
    parser.add_argument(
        "--harmonize",
        action="store_true",
        help=(
            "match every view's colour to the atlas already baked before "
            "projecting it (default: off; not material alone)"
        ),
    )
    parser.add_argument(
        "--auto-prompt",
        dest="auto_prompt",
        action="store_true",
        help=(
            "caption the mesh with the backend's interrogator and use that as "
            "the prompt when -p is empty; an explicit -p still overrides the "
            "caption (default: off; captions untextured meshes poorly)"
        ),
    )
    parser.add_argument(
        "--ao",
        action="store_true",
        help=(
            "bake ambient occlusion and multiply it into the atlas before "
            "export, writing <out>_AO.png (default: off; good but ~11.6 s)"
        ),
    )
    parser.add_argument(
        "--ao-res",
        type=_positive_int,
        default=DEFAULT_AO_RES,
        help=f"AO bake resolution in pixels (default: {DEFAULT_AO_RES})",
    )
    parser.add_argument(
        "--ao-strength",
        type=_unit_interval,
        default=DEFAULT_AO_STRENGTH,
        help=(
            "AO darkening strength in [0, 1] "
            f"(default: {DEFAULT_AO_STRENGTH})"
        ),
    )
    parser.add_argument(
        "--grow",
        dest="grow",
        action="store_true",
        help=(
            "EXPERIMENTAL: replace the independent view sweep with sequential "
            "growth (each view continues the atlas painted so far, via masked "
            "img2img). On the fallback spz_ctl backend the masked holes stay "
            "dark (no latent inpaint), so it is not worth enabling there; "
            "Forge is the reference backend. See bench/RESULTS.md (default: off)"
        ),
    )
    parser.add_argument(
        "--grow-denoise",
        type=_unit_interval,
        default=DEFAULT_GROW_DENOISE,
        help=(
            "img2img denoising strength for --grow holes "
            f"(default: {DEFAULT_GROW_DENOISE:.2f}; masked pixels start as "
            "latent noise, so they need near-full denoising)"
        ),
    )
    parser.add_argument(
        "--retopo",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "after the final atlas is built, quadric-decimate + re-unwrap to "
            "N faces and transfer the existing texture onto the new UVs (no "
            "new diffusion); exports the low-poly asset (default: 0, off)"
        ),
    )
    parser.add_argument(
        "--retopo-samples",
        type=_positive_int,
        default=DEFAULT_RETOPO_SAMPLES,
        metavar="N",
        help=(
            "surface samples used for the retopo texture transfer "
            f"(default: {DEFAULT_RETOPO_SAMPLES})"
        ),
    )
    parser.add_argument(
        "--atlas-inpaint",
        dest="atlas_inpaint",
        action="store_true",
        help=(
            "EXPERIMENTAL: one masked img2img pass over the finished atlas to "
            "repaint empty texels (or low-confidence texels and seams with "
            "--atlas-inpaint-mode all). No depth context: it can invent "
            "scenery in large holes (default: off)"
        ),
    )
    parser.add_argument(
        "--atlas-inpaint-denoise",
        type=_unit_interval,
        default=DEFAULT_ATLAS_INPAINT_DENOISE,
        help=(
            "img2img denoising strength for --atlas-inpaint "
            f"(default: {DEFAULT_ATLAS_INPAINT_DENOISE:.2f}, deliberately "
            "below the module default 0.90)"
        ),
    )
    parser.add_argument(
        "--atlas-inpaint-mode",
        default="holes",
        choices=_ATLAS_INPAINT_MODES,
        help=(
            "which texels --atlas-inpaint repaints: holes = empty texels only; "
            "all = empty + low-confidence texels + view seams (default: holes)"
        ),
    )
    parser.add_argument(
        "--style",
        default="",
        metavar="TEXT",
        help=(
            "extra material/style text appended to the prompt shared by every "
            "view (default: none)"
        ),
    )
    parser.add_argument(
        "--no-style-lock",
        dest="style_lock",
        action="store_false",
        help=(
            "send --prompt/--negative verbatim instead of composing the shared "
            "material lock (default: style lock on)"
        ),
    )
    parser.add_argument(
        "--res",
        type=_positive_int,
        default=1024,
        help="render and generation resolution in pixels (default: 1024)",
    )
    parser.add_argument(
        "--atlas",
        type=_positive_int,
        default=2048,
        help="baked texture atlas size in pixels (default: 2048)",
    )
    parser.add_argument(
        "--unwrap",
        default="auto",
        choices=("auto", "always", "never"),
        help=(
            "unwrap UV-less inputs: auto unwraps only when the input has no "
            "UVs, always re-unwraps even UV-mapped meshes, never fails instead "
            "(default: auto)"
        ),
    )
    parser.add_argument(
        "--unwrap-strategy",
        default="auto",
        choices=("auto", "xatlas", "box"),
        help=(
            "unwrapper to use: auto tries xatlas and falls back to the "
            "chart-bounded box projection when xatlas fragments the surface "
            "(and skips the xatlas trial for Poisson reconstructions); xatlas "
            "or box force one path (default: auto)"
        ),
    )
    parser.add_argument(
        "--splat-depth",
        type=_positive_int,
        default=9,
        help=(
            "Poisson octree depth used to mesh point clouds/splats; higher is "
            "more detailed but slower and hungrier (default: 9)"
        ),
    )
    parser.add_argument(
        "--splat-points",
        type=_positive_int,
        default=400_000,
        metavar="N",
        help=(
            "deterministic cap on the points fed to Poisson for "
            "point-cloud/splat input (default: 400000)"
        ),
    )
    parser.add_argument(
        "--splat-opacity-min",
        type=_opacity_threshold,
        default=0.05,
        metavar="P",
        help=(
            "drop splats with opacity below P (0..1, or 'none' to keep all); "
            "ignored for inputs without an opacity property (default: 0.05)"
        ),
    )
    parser.add_argument(
        "--steps",
        type=_positive_int,
        default=28,
        help="sampling steps per view (default: 28)",
    )
    parser.add_argument(
        "--cfg",
        type=_positive_float,
        default=7.0,
        help="classifier-free guidance scale (default: 7.0)",
    )
    parser.add_argument(
        "--sampler",
        default="DPM++ 2M",
        help="A1111 sampler name (default: DPM++ 2M)",
    )
    parser.add_argument(
        "--scheduler",
        default="Karras",
        help="A1111 scheduler name, sent as 'scheduler' (default: Karras)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "random seed, chosen once and reused for every view; omitted means "
            "pick a random one"
        ),
    )
    parser.add_argument(
        "--control-weight",
        type=_positive_float,
        default=0.85,
        help="ControlNet conditioning weight (default: 0.85)",
    )
    parser.add_argument(
        "--control-guidance-end",
        type=_unit_interval,
        default=1.0,
        help="fraction of steps at which ControlNet stops (default: 1.0)",
    )
    parser.add_argument(
        "--controlnet-model",
        default=None,
        help="depth ControlNet model name (default: auto-pick from the server)",
    )
    parser.add_argument(
        "--no-probe",
        dest="probe",
        action="store_false",
        help=(
            "skip the ControlNet liveness probe and trust --mode "
            "(auto then behaves like controlnet)"
        ),
    )
    parser.add_argument(
        "--require-controlnet",
        action="store_true",
        help=(
            "probe even in controlnet mode and abort with exit code 3 if the "
            "server ignores ControlNet"
        ),
    )
    parser.add_argument(
        "--facing-power",
        type=_non_negative_float,
        default=2.0,
        help="exponent of the facing falloff used when baking (default: 2.0)",
    )
    parser.add_argument(
        "--dilate",
        type=_non_negative_int,
        default=5,
        help="seam dilation radius in atlas texels (default: 5)",
    )
    parser.add_argument(
        "--no-art-mask",
        dest="art_mask",
        action="store_false",
        help=(
            "bake the generated art's conditioning backdrop (blue/lavender) "
            "onto the mesh instead of rejecting those pixels (default: reject "
            "backdrop; see spz_tex.artmask)"
        ),
    )
    parser.add_argument(
        "--depth-contrast",
        type=_positive_float,
        default=1.0,
        help="near-plane contrast boost for depth maps, 1.0 = plain ramp (default: 1.0)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="A1111/Forge host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="A1111/Forge port (default: 7860)",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=900.0,
        help="generation request timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="directory for intermediates (default: ./work/<mesh stem>)",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help=(
            "keep intermediate files (default: keep only on failure, and "
            "always with --verbose or --dry-run)"
        ),
    )
    parser.add_argument(
        "--save-views",
        action="store_true",
        help="write every generated image and depth map into the work dir",
    )
    parser.add_argument(
        "--preview",
        dest="preview",
        action="store_true",
        default=True,
        help=(
            "write a <out>_preview.png contact sheet of lit orbit views "
            "(default: on)"
        ),
    )
    parser.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="skip the preview contact sheet",
    )
    parser.add_argument(
        "--preview-gif",
        dest="preview_gif",
        action="store_true",
        help="also write a <out>_turntable.gif orbit animation",
    )
    parser.add_argument(
        "--pbr",
        dest="pbr",
        action="store_true",
        help=(
            "derive and write roughness/height/metallic maps next to the "
            "texture"
        ),
    )
    parser.add_argument(
        "--udim-files",
        dest="udim_files",
        action="store_true",
        help="write per-UDIM side-car PNGs plus a JSON texture manifest",
    )
    parser.add_argument(
        "--ip-adapter",
        dest="ip_adapter",
        action="store_true",
        help=(
            "add an IP-Adapter reference unit (first view as reference); fails "
            "with a clear message when the server has no IP-Adapter module"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="render and save depth maps, then stop without touching the API",
    )
    parser.add_argument(
        "--background",
        type=parse_background,
        default=_parse_background(DEFAULT_BACKGROUND),
        metavar="COLOR",
        help="atlas background colour as #RRGGBB or r,g,b (default: #181818)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="per-view logging and a traceback on unexpected errors",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _server_url(host: str, port: int) -> str:
    host = str(host).strip()
    if "://" in host:
        return host.rstrip("/")
    return f"http://{host}:{int(port)}"


def _ingest_line(
    report: IngestReport, mesh: MeshData, path: Path
) -> str:
    """Header line describing what the ingestion front door accepted.

    Example: ``splat (150k points) → 150k faces → box unwrap, 14 charts in 0.4s``.
    """
    if report.kind == "mesh":
        line = (
            f"input     mesh | {mesh.vertex_count} verts, "
            f"{mesh.face_count} faces"
        )
    else:
        line = (
            f"input     {report.kind} "
            f"({format_count(report.source_points)} points) → "
            f"{format_count(mesh.face_count)} faces"
        )
    if report.unwrapped:
        detail = ""
        if report.unwrap_strategy:
            detail = f"{report.unwrap_strategy} unwrap"
            if report.charts:
                detail += f", {report.charts} chart{'s' if report.charts != 1 else ''}"
        if detail:
            line += f" → {detail} in {report.unwrap_seconds:.1f}s"
        else:
            line += f" → unwrapped in {report.unwrap_seconds:.1f}s"
    return f"{line}  [{path}]"


def _fmt_size(path: Path) -> str:
    try:
        size = float(path.stat().st_size)
    except OSError:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"  # pragma: no cover - unreachable


def _resolve_output_base(output: str | Path | None, mesh_name: str) -> Path:
    """Return the output path stem (no extension) for exports.

    ``None`` -> ``./out/<mesh>_textured``.  A value with **no extension** that
    either ends in a path separator or names an existing directory is treated
    as a directory and gets ``<mesh>_textured`` appended (``-o out/`` ->
    ``out/<mesh>_textured``).  Anything else is used as the stem, with a
    mesh/asset extension stripped (``-o hero.glb`` -> ``hero``).
    """
    if output is None or str(output).strip() == "":
        return Path("out") / f"{mesh_name}_textured"
    raw = str(output)
    path = Path(raw)
    directory_like = path.suffix == "" and (
        raw.endswith(("/", "\\")) or (path.exists() and path.is_dir())
    )
    if directory_like:
        return path / f"{mesh_name}_textured"
    if path.suffix.lower() in _OUTPUT_SUFFIXES:
        path = path.with_suffix("")
    return path


def _validate_options(
    *, prompt: str, views: int | str, res: int, atlas: int, steps: int,
    cfg: float, dilate: int, format: str, facing_power: float, timeout: float,
    mode: str = "auto", denoise: float = DEFAULT_DENOISE,
    require_controlnet: bool = False, probe: bool = True,
    target_coverage: float = DEFAULT_TARGET_COVERAGE,
    refine_passes: int = 0,
    refine_denoise: float = DEFAULT_REFINE_DENOISE,
    require_prompt: bool = True,
    seam_band: int = DEFAULT_SEAM_BAND,
    grow_denoise: float = DEFAULT_GROW_DENOISE,
    ao_res: int = DEFAULT_AO_RES,
    unwrap: str = "auto",
    unwrap_strategy: str = "auto",
    splat_depth: int = 9,
    splat_points: int = 400_000,
    splat_opacity_min: float | None = 0.05,
    retopo: int = 0,
    retopo_samples: int = DEFAULT_RETOPO_SAMPLES,
    atlas_inpaint: bool = False,
    atlas_inpaint_denoise: float = DEFAULT_ATLAS_INPAINT_DENOISE,
    atlas_inpaint_mode: str = "holes",
    dry_run: bool = False,
) -> None:
    if require_prompt and not str(prompt).strip():
        raise UsageError('the prompt is empty; pass -p/--prompt "..."')
    if isinstance(views, str):
        if views.strip().lower() != "auto":
            raise UsageError("--views must be a positive integer or 'auto'")
    elif int(views) < 1:
        raise UsageError("--views must be >= 1")
    if int(res) < 16:
        raise UsageError("--res must be >= 16")
    if int(atlas) < 16:
        raise UsageError("--atlas must be >= 16")
    if int(steps) < 1:
        raise UsageError("--steps must be >= 1")
    if not np.isfinite(float(cfg)) or float(cfg) <= 0.0:
        raise UsageError("--cfg must be > 0")
    if int(dilate) < 0:
        raise UsageError("--dilate must be >= 0")
    if float(facing_power) < 0.0:
        raise UsageError("--facing-power must be >= 0")
    if float(timeout) <= 0.0:
        raise UsageError("--timeout must be > 0")
    if str(format).lower() not in _FORMATS:
        raise UsageError(f"--format must be one of {', '.join(_FORMATS)}")
    if str(mode).lower() not in _MODES:
        raise UsageError(f"--mode must be one of {', '.join(_MODES)}")
    if not np.isfinite(float(denoise)) or not 0.0 <= float(denoise) <= 1.0:
        raise UsageError("--denoise must be in [0, 1]")
    if not np.isfinite(float(target_coverage)) or not (
        0.0 <= float(target_coverage) <= 1.0
    ):
        raise UsageError("--target-coverage must be in [0, 1]")
    if int(refine_passes) < 0:
        raise UsageError("--refine must be >= 0")
    if not np.isfinite(float(refine_denoise)) or not (
        0.0 <= float(refine_denoise) <= 1.0
    ):
        raise UsageError("--refine-denoise must be in [0, 1]")
    if int(seam_band) < 0:
        raise UsageError("--seam-band must be >= 0")
    if not np.isfinite(float(grow_denoise)) or not (
        0.0 < float(grow_denoise) <= 1.0
    ):
        raise UsageError("--grow-denoise must be in (0, 1]")
    if int(ao_res) < 4:
        raise UsageError("--ao-res must be >= 4")
    if str(unwrap).strip().lower() not in {"auto", "always", "never"}:
        raise UsageError("--unwrap must be one of auto, always, never")
    if str(unwrap_strategy).strip().lower() not in {"auto", "xatlas", "box"}:
        raise UsageError("--unwrap-strategy must be one of auto, xatlas, box")
    if int(splat_depth) < 2:
        raise UsageError("--splat-depth must be >= 2")
    if int(splat_points) < 200:
        raise UsageError("--splat-points must be >= 200")
    if splat_opacity_min is not None and not (
        np.isfinite(float(splat_opacity_min))
        and 0.0 <= float(splat_opacity_min) <= 1.0
    ):
        raise UsageError("--splat-opacity-min must be in [0, 1] or 'none'")
    if int(retopo) < 0:
        raise UsageError("--retopo must be >= 0 (0 turns it off)")
    if 0 < int(retopo) < MIN_RETOPO_FACES:
        raise UsageError(
            f"--retopo must be 0 or >= {MIN_RETOPO_FACES} faces, got {int(retopo)}"
        )
    if int(retopo_samples) < 1:
        raise UsageError("--retopo-samples must be >= 1")
    if int(retopo) > 0 and dry_run:
        raise UsageError(
            "--retopo needs the baked texture to transfer, but --dry-run stops "
            "after the depth maps and bakes nothing; drop --retopo or --dry-run"
        )
    if str(atlas_inpaint_mode).strip().lower() not in _ATLAS_INPAINT_MODES:
        raise UsageError(
            "--atlas-inpaint-mode must be one of "
            f"{', '.join(_ATLAS_INPAINT_MODES)}"
        )
    if not np.isfinite(float(atlas_inpaint_denoise)) or not (
        0.0 <= float(atlas_inpaint_denoise) <= 1.0
    ):
        raise UsageError("--atlas-inpaint-denoise must be in [0, 1]")
    if atlas_inpaint and dry_run:
        raise UsageError(
            "--atlas-inpaint needs a baked atlas, but --dry-run stops after "
            "the depth maps; drop --atlas-inpaint or --dry-run"
        )
    if require_controlnet and str(mode).lower() == "img2img":
        raise UsageError(
            "--require-controlnet cannot be combined with --mode img2img; "
            "use --mode auto or --mode controlnet"
        )
    if require_controlnet and not probe:
        raise UsageError(
            "--require-controlnet needs the liveness probe; drop --no-probe"
        )


def _inert_error(result: ProbeResult) -> A1111Error:
    """Build the exit-3 error for ``--require-controlnet`` on an inert server."""
    return A1111Error(
        f"the server accepts but ignores ControlNet (probe: {result.reason}); "
        "--require-controlnet is set, so aborting. " + _CONTROLNET_HINT
    )


def _choose_mode(
    requested: str,
    *,
    client: object,
    model: str | None,
    probe: bool,
    require_controlnet: bool,
) -> tuple[str, ProbeResult | None]:
    """Resolve ``--mode`` into the strategy actually used.

    Returns ``(resolved_mode, probe_result)``.  The probe result is ``None``
    when no probe ran (explicit mode, or ``--no-probe`` in auto).  Raises
    :class:`~spz_tex.a1111.A1111Error` when ``require_controlnet`` is set and
    the backend proves inert, so the CLI exits with code 3.
    """
    requested = str(requested).lower()
    if requested == "img2img":
        return "img2img", None
    if requested == "controlnet":
        if not require_controlnet:
            return "controlnet", None
        result = controlnet_active(client, model=model)
        if not result.active:
            raise _inert_error(result)
        return "controlnet", result

    if not probe:
        return "controlnet", None
    result = controlnet_active(client, model=model)
    if result.active:
        return "controlnet", result
    if require_controlnet:
        raise _inert_error(result)
    return "img2img", result


def _mode_line(
    resolved: str,
    *,
    requested: str,
    denoise: float,
    probe_result: ProbeResult | None,
) -> tuple[str, str]:
    """Return ``(header_line, summary_line)`` describing the chosen mode.

    A probe is reported exactly once in the summary, never in the per-view
    timing table.
    """
    requested = str(requested).lower()
    if resolved == "img2img":
        header = f"mode      img2img (denoise {float(denoise):.2f})"
        if probe_result is not None:
            header += (
                f" - ControlNet inert, probed in {probe_result.seconds:.1f}s"
            )
        elif requested == "img2img":
            header += ", requested"
        else:
            header += ", probe skipped"
    else:
        if probe_result is not None:
            detail = f"probe ok, {probe_result.seconds:.1f}s"
        elif requested == "controlnet":
            detail = "requested, no probe"
        else:
            detail = "auto, probe skipped"
        header = f"mode      controlnet ({detail})"

    if probe_result is None:
        summary = ""
    else:
        state = "active" if probe_result.active else "inert"
        summary = (
            f"probe     ControlNet {state} in {probe_result.seconds:.1f}s: "
            f"{probe_result.reason}"
        )
    return header, summary


def _ipadapter_setup(client: object) -> tuple[str, list[str]]:
    """Return ``(module, server_modules)`` for ``--ip-adapter``, or fail clearly.

    Discovery is delegated to :meth:`spz_tex.a1111.A1111Client.
    list_ipadapter_modules` so this helper never invents a module the server
    cannot resolve.  Every failure is an :class:`~spz_tex.a1111.A1111Error`
    (exit 3) whose message says the feature is unavailable and how to fix it.
    """
    getter = getattr(client, "list_ipadapter_modules", None)
    if getter is None:
        raise A1111Error(
            "--ip-adapter needs a server that can list its ControlNet modules, "
            "but the configured client cannot. Use the real A1111/Forge client "
            "or omit --ip-adapter."
        )
    try:
        modules = [str(name) for name in (getter() or []) if str(name).strip()]
    except A1111Error as exc:
        raise A1111Error(
            f"--ip-adapter is not available on this server: {exc}"
        ) from exc
    if not modules:
        raise A1111Error(
            "--ip-adapter is not available on this server: sd-webui-controlnet "
            "is present but lists no IP-Adapter module. Install an IP-Adapter "
            "module such as 'CLIP-ViT-bigG (IPAdapter)', refresh the ControlNet "
            "panel, then retry; or omit --ip-adapter."
        )
    module = (
        DEFAULT_IPADAPTER_MODULE
        if DEFAULT_IPADAPTER_MODULE in modules
        else modules[0]
    )
    return module, modules


def _ipadapter_unit(
    module: str, modules: list[str], reference: Image.Image
) -> dict:
    """Build the per-request IP-Adapter unit once a reference image exists."""
    return {
        "image": reference,
        "weight": IP_ADAPTER_WEIGHT,
        "module": module,
        "server_modules": list(modules),
    }


#: 8-neighbour offsets used by ``UvBaker.finalize_seams``; kept local so the
#: CLI can count the same dominance boundary without importing a private name.
_NEIGHBOUR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


def _seam_boundary_texels(baker: UvBaker) -> int:
    """Number of written texels adjacent to a different dominant view.

    This is the boundary ``UvBaker.finalize_seams`` relaxes (8-neighbour,
    written-only).  Zero means there is no view boundary to blend - typically
    a single view, which the CLI reports as "skipped (single view)".
    """
    dominant = np.asarray(baker.dominant_view_map())
    written = np.asarray(baker.weight_map()) > 0.0
    if not written.any():
        return 0
    present = np.unique(dominant[written])
    if int(np.count_nonzero(present >= 0)) <= 1:
        return 0

    height, width = written.shape
    padded_dominant = np.pad(dominant, 1, constant_values=-1)
    padded_written = np.pad(written, 1, constant_values=False)
    boundary = np.zeros_like(written)
    for dy, dx in _NEIGHBOUR_OFFSETS:
        neighbour_dominant = padded_dominant[
            1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width
        ]
        neighbour_written = padded_written[
            1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width
        ]
        boundary |= written & neighbour_written & (neighbour_dominant != dominant)
    return int(np.count_nonzero(boundary))


def _apply_seam_blend(
    baker: UvBaker,
    *,
    enabled: bool,
    band_px: int,
    say: Callable[[str], None],
) -> SeamStats:
    """Run :meth:`UvBaker.finalize_seams` and report what happened.

    Called after the final bake/refine and before ``baker.result()``, so the
    exported atlas is the relaxed field.  A single-view atlas (or a disabled
    flag) is reported instead of silently doing nothing.
    """
    if not enabled:
        say("seams     skipped (disabled)")
        return SeamStats(applied=False, band_px=int(band_px))

    boundary = _seam_boundary_texels(baker)
    if boundary <= 0:
        say("seams     skipped (single view)")
        return SeamStats(applied=True, band_px=int(band_px))

    started = time.perf_counter()
    baker.finalize_seams(band_px=int(band_px))
    seconds = time.perf_counter() - started
    say(
        f"seams     boundary texels {boundary}  "
        f"band {int(band_px)}px  {seconds:.1f}s"
    )
    return SeamStats(
        applied=True,
        changed=True,
        boundary_texels=boundary,
        band_px=int(band_px),
        seconds=seconds,
    )


def _texture_coverage(
    texture: Image.Image, baker: UvBaker, background: tuple[int, int, int]
) -> float:
    """Fraction of UV-covered texels that are not the atlas background.

    This is measured from the *image*, not from the baker: an atlas-space
    inpaint changes pixels without changing any weight, so ``baker.coverage()``
    is structurally incapable of moving and must not be reported afterwards.
    """
    covered = np.asarray(baker.uv_covered_mask(), dtype=bool)
    total = int(np.count_nonzero(covered))
    if total == 0:
        return 0.0
    pixels = np.asarray(texture.convert("RGB"))
    painted = np.any(
        pixels != np.asarray(background, dtype=np.uint8), axis=-1
    )
    return float(np.count_nonzero(painted & covered)) / float(total)


def _retopo_line(report: RetopoReport) -> str:
    """The one-line retopo report, e.g. ``248,215 -> 20,000 faces, ...``."""
    line = (
        f"retopo    {report.faces_before:,} -> {report.faces_after:,} faces, "
        f"{report.charts} chart{'s' if report.charts != 1 else ''}, "
        f"texture transferred in {report.seconds:.1f}s"
    )
    if report.strategy:
        line += f"  [{report.strategy} unwrap]"
    return line


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_texture(
    mesh_path: str | Path,
    prompt: str,
    *,
    client: object | None = None,
    negative: str = DEFAULT_NEGATIVE,
    output: str | Path | None = None,
    format: str = "both",
    views: int | str = 6,
    target_coverage: float = DEFAULT_TARGET_COVERAGE,
    res: int = 1024,
    atlas: int = 2048,
    unwrap: str = "auto",
    unwrap_strategy: str = "auto",
    splat_depth: int = 9,
    splat_points: int = 400_000,
    splat_opacity_min: float | None = 0.05,
    retopo: int = 0,
    retopo_samples: int = DEFAULT_RETOPO_SAMPLES,
    atlas_inpaint: bool = False,
    atlas_inpaint_denoise: float = DEFAULT_ATLAS_INPAINT_DENOISE,
    atlas_inpaint_mode: str = "holes",
    steps: int = 28,
    cfg: float = 7.0,
    sampler: str = "DPM++ 2M",
    scheduler: str = "Karras",
    seed: int | None = None,
    control_weight: float = 0.85,
    control_guidance_end: float = 1.0,
    controlnet_model: str | None = None,
    mode: str = "auto",
    denoise: float = DEFAULT_DENOISE,
    refine_passes: int = 0,
    refine_denoise: float = DEFAULT_REFINE_DENOISE,
    seam_blend: bool = True,
    seam_band: int = DEFAULT_SEAM_BAND,
    harmonize: bool = False,
    ao: bool = False,
    ao_res: int = DEFAULT_AO_RES,
    ao_strength: float = DEFAULT_AO_STRENGTH,
    auto_prompt: bool = False,
    grow: bool = False,
    grow_denoise: float = DEFAULT_GROW_DENOISE,
    style: str = "",
    style_lock: bool = True,
    preview: bool = True,
    preview_gif: bool = False,
    pbr: bool = False,
    udim_files: bool = False,
    ip_adapter: bool = False,
    probe: bool = True,
    require_controlnet: bool = False,
    facing_power: float = 2.0,
    dilate: int = 5,
    depth_contrast: float = 1.0,
    art_mask: bool = True,
    host: str = "127.0.0.1",
    port: int = 7860,
    timeout: float = 900.0,
    work_dir: str | Path | None = None,
    keep_work: bool = False,
    save_views: bool = False,
    dry_run: bool = False,
    background: tuple[int, int, int] | str = _parse_background(DEFAULT_BACKGROUND),
    verbose: bool = False,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> RunResult:
    """Run the full prompt-to-texture pipeline and return a :class:`RunResult`.

    Parameters mirror the CLI options.  ``client`` is any object with a
    ``generate(GenerationRequest) -> GenerationResult`` method; discovery
    methods (``ping``, ``current_checkpoint``, ``pick_depth_controlnet``) are
    used when present, so a minimal fake only needs ``generate``.  ``None``
    builds a real :class:`~spz_tex.a1111.A1111Client` unless ``dry_run`` is
    set.

    ``mode="auto"`` runs :func:`spz_tex.probe.controlnet_active` before the
    first view (unless ``probe`` is false) and falls back to normals-seeded
    ``img2img`` when the server ignores ControlNet.  ``require_controlnet``
    turns that fallback into a hard :class:`~spz_tex.a1111.A1111Error`.

    Raises
    ------
    UsageError
        Invalid option values.
    spz_tex.geometry.MissingUvError / GeometryError
        The mesh cannot be loaded or has no UVs.
    spz_tex.types.UvLayoutError
        The UV set cannot be laid out.
    spz_tex.a1111.A1111Error
        The backend is unreachable or a request failed.
    """
    started = time.perf_counter()
    stdout = sys.stdout if stream is None else stream
    stderr = sys.stderr if err_stream is None else err_stream

    def say(message: str = "") -> None:
        try:
            print(message, file=stdout)
        except UnicodeEncodeError:
            # A Windows console may be cp1252; keep the header readable rather
            # than crashing on the ``→`` separator.
            print(str(message).replace("→", "->"), file=stdout)

    def warn(message: str) -> None:
        print(f"warning: {message}", file=stderr)

    auto_requested = bool(auto_prompt) or not str(prompt).strip()
    if not str(prompt).strip() and not auto_prompt:
        raise UsageError(
            'the prompt is empty; pass -p/--prompt "..." or --auto-prompt'
        )
    _validate_options(
        prompt=prompt,
        views=views,
        res=res,
        atlas=atlas,
        steps=steps,
        cfg=cfg,
        dilate=dilate,
        format=format,
        facing_power=facing_power,
        timeout=timeout,
        mode=mode,
        denoise=denoise,
        require_controlnet=require_controlnet,
        probe=probe,
        target_coverage=target_coverage,
        refine_passes=refine_passes,
        refine_denoise=refine_denoise,
        require_prompt=not auto_requested,
        seam_band=seam_band,
        grow_denoise=grow_denoise,
        ao_res=ao_res,
        unwrap=unwrap,
        unwrap_strategy=unwrap_strategy,
        splat_depth=splat_depth,
        splat_points=splat_points,
        splat_opacity_min=splat_opacity_min,
        retopo=retopo,
        retopo_samples=retopo_samples,
        atlas_inpaint=atlas_inpaint,
        atlas_inpaint_denoise=atlas_inpaint_denoise,
        atlas_inpaint_mode=atlas_inpaint_mode,
        dry_run=dry_run,
    )

    if isinstance(background, str):
        try:
            background = _parse_background(background)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
    background = tuple(int(channel) for channel in background)  # type: ignore[assignment]
    if len(background) != 3 or any(c < 0 or c > 255 for c in background):
        raise UsageError("--background must be three channels in 0..255")

    fmt = str(format).lower()
    mesh_path = Path(mesh_path)

    # -- preflight ---------------------------------------------------------
    ingest = IngestReport()
    mesh = load_any(
        mesh_path,
        unwrap=unwrap,
        unwrap_strategy=unwrap_strategy,
        atlas_resolution=atlas,
        splat_max_points=splat_points,
        splat_depth=splat_depth,
        splat_opacity_min=splat_opacity_min,
        report=ingest,
    )  # IngestError / MissingUvError / GeometryError -> exit 2
    layout = build_uv_layout(mesh)  # UvLayoutError -> exit 2
    auto_views = isinstance(views, str) and views.strip().lower() == "auto"
    report: dict | None = None
    if auto_views:
        planned = plan_views_adaptive(
            mesh,
            target_coverage=float(target_coverage),
            width=int(res),
            height=int(res),
        )
        report = coverage_report(mesh, planned)
    else:
        planned = plan_views(
            mesh, n_views=int(views), width=int(res), height=int(res)
        )
    estimated = estimate_coverage(mesh, planned)

    # The positive text is shared by every view: compose it once so no
    # per-view difference can let SD re-invent the material.  With
    # --auto-prompt the caption is only known after the backend is reachable,
    # so composition moves into the client block below and the prompt is left
    # empty here.
    if auto_requested and not str(prompt).strip():
        effective_prompt = ""
        effective_negative = negative_for_consistency(negative) if style_lock else str(negative)
        auto_used = False
    elif style_lock:
        effective_prompt, _composed_negative = compose_prompt(prompt, style)
        effective_negative = negative_for_consistency(negative)
        auto_used = False
    else:
        effective_prompt = str(prompt)
        effective_negative = str(negative)
        auto_used = False

    seed_source = "fixed"
    if seed is None:
        seed = random.SystemRandom().randrange(0, 2**31 - 1)
        seed_source = "random"
    seed = int(seed)
    if not 0 <= seed <= 2**32 - 1:
        raise UsageError("--seed must be between 0 and 4294967295")

    work = Path(work_dir) if work_dir is not None else Path("work") / mesh.name
    base = _resolve_output_base(output, mesh.name)
    keep = bool(keep_work or verbose or dry_run)

    say(f"spz-tex {__version__}")
    say(_ingest_line(ingest, mesh, mesh_path))
    if ingest.kind == "splat":
        warn(
            "the splat was reconstructed into a triangle mesh with Poisson; "
            "the textured result is an approximation of the splat, not its "
            "original gaussian geometry"
        )
    elif ingest.kind == "points":
        warn(
            "the point cloud was reconstructed into a triangle mesh with "
            "Poisson; the textured result is an approximation of the input, "
            "not its original surface"
        )
    if atlas_inpaint:
        warn(ATLAS_INPAINT_WARNING)
    if layout.udim:
        tiles = ", ".join(str(index) for index in layout.tile_indices)
        say(
            f"uv        {layout.tile_count} UDIM tiles ({tiles}), flattened "
            f"into one {layout.grid[0]}x{layout.grid[1]} atlas"
        )
    else:
        say("uv        1 tile")
    if auto_views and report is not None:
        say(
            f"views     auto planned {len(planned)} cameras  "
            f"(target {float(target_coverage) * 100:.1f}% area coverage)"
        )
        azimuth, elevation = report["worst_direction"]
        say(
            f"coverage  faces {report['face_fraction'] * 100:.1f}%  "
            f"area {report['area_fraction'] * 100:.1f}%  "
            f"worst az{azimuth:.0f}_el{elevation:+.0f}"
        )
    else:
        say(
            f"views     {len(planned)} cameras, estimated surface coverage "
            f"{estimated * 100:.1f}%"
        )
    if effective_prompt != str(prompt):
        say(f"prompt    {effective_prompt}")
    say(f"seed      {seed} ({seed_source})")
    if estimated < 0.9:
        warn(
            f"the planned cameras only see about {estimated * 100:.1f}% of the "
            "model surface; raise --views for a fully textured result"
        )

    views_dir = work / "views"

    def save_depth(label: str, depth: Image.Image) -> Path:
        views_dir.mkdir(parents=True, exist_ok=True)
        path = views_dir / f"{label}_depth.png"
        depth.save(path, format="PNG")
        return path

    client_obj = client
    owns_client = False
    checkpoint: str | None = None
    model = controlnet_model
    resolved_mode = str(mode).lower()
    probe_result: ProbeResult | None = None
    timings: list[ViewTiming] = []
    depth_paths: list[Path] = []
    outputs: list[Path] = []
    texture: Image.Image | None = None
    texture_path: Path | None = None
    coverage = 0.0
    mode_summary = ""
    base_request: GenerationRequest | None = None
    ip_module: str | None = None
    ip_modules: list[str] = []
    ip_reference: Image.Image | None = None
    refine_records: list[RefinePass] = []
    coverage_before_refine: float | None = None
    preview_path: Path | None = None
    gif_path: Path | None = None
    pbr_paths: list[Path] = []
    udim_paths: list[Path] = []
    seam_stats: SeamStats | None = None
    ao_stats: AoStats | None = None
    retopo_stats: RetopoReport | None = None
    atlas_inpaint_stats: AtlasInpaintReport | None = None
    inpaint_coverage_before: float | None = None
    inpaint_coverage_after: float | None = None

    try:
        if not dry_run:
            if client_obj is None:
                base_url = _server_url(host, port)
                client_obj = A1111Client(base_url, timeout=float(timeout))
                owns_client = True
            else:
                base_url = _server_url(host, port)

            pinger = getattr(client_obj, "ping", None)
            if pinger is not None and not pinger():
                raise A1111Error(
                    f"Could not connect to Stable Diffusion WebUI at {base_url}. "
                    "Start stable-diffusion-webui-forge (or A1111) with the "
                    "--api flag, then check --host/--port."
                )

            getter = getattr(client_obj, "current_checkpoint", None)
            if getter is not None:
                try:
                    checkpoint = getter()
                except A1111Error as exc:  # discovery must not block generation
                    warn(f"could not read the loaded checkpoint: {exc}")

            if auto_requested:
                # Captions untextured meshes poorly, so this is opt-in and the
                # caption is always printed.  An explicit -p wins over it.
                caption = suggest_prompt(client_obj, mesh, style=style or None)
                if str(prompt).strip():
                    say(f"prompt    {prompt} (explicit; auto caption ignored)")
                elif caption:
                    prompt = caption
                    auto_used = True
                    say(f"prompt    {caption} (auto)")
                else:
                    raise UsageError(
                        "--auto-prompt could not caption the mesh (the "
                        "interrogator is unavailable or returned nothing); "
                        "pass -p/--prompt explicitly"
                    )
                if style_lock:
                    effective_prompt, _composed_negative = compose_prompt(
                        prompt, style
                    )
                    effective_negative = negative_for_consistency(negative)
                else:
                    effective_prompt = str(prompt)
                    effective_negative = str(negative)

            picker = getattr(client_obj, "pick_depth_controlnet", None)
            if picker is not None:
                model = picker(model)

            # The probe must finish before the run starts so a broken ControlNet
            # never silently costs a whole multi-view render.  ``--require-
            # controlnet`` turns the fallback into exit 3 here.
            resolved_mode, probe_result = _choose_mode(
                mode,
                client=client_obj,
                model=model,
                probe=probe,
                require_controlnet=require_controlnet,
            )
            if resolved_mode == "img2img" and probe_result is not None:
                warn(CONTROLNET_INERT_MESSAGE)

            header, mode_summary = _mode_line(
                resolved_mode,
                requested=mode,
                denoise=denoise,
                probe_result=probe_result,
            )
            say(header)

            if resolved_mode == "img2img":
                say(
                    f"server    {base_url}  checkpoint: {checkpoint or '<unknown>'}"
                    "  conditioning: img2img (normals init)"
                )
            else:
                say(
                    f"server    {base_url}  checkpoint: {checkpoint or '<unknown>'}"
                    f"  controlnet: {model or '<auto>'}"
                )

            if ip_adapter:
                if resolved_mode != "controlnet":
                    raise A1111Error(
                        "--ip-adapter needs ControlNet conditioning, but this "
                        "run resolved to img2img (the server ignores "
                        "ControlNet). Fix ControlNet conditioning or omit "
                        "--ip-adapter."
                    )
                ip_module, ip_modules = _ipadapter_setup(client_obj)
                say(
                    f"ipadapter {ip_module}  "
                    "(first view becomes the reference for the rest)"
                )

            base_request = GenerationRequest(
                prompt=effective_prompt,
                negative_prompt=effective_negative,
                steps=int(steps),
                cfg_scale=float(cfg),
                sampler_name=str(sampler),
                scheduler_name=str(scheduler),
                seed=seed,
                width=int(res),
                height=int(res),
                controlnet_model=model,
                controlnet_weight=float(control_weight),
                controlnet_guidance_start=0.0,
                controlnet_guidance_end=float(control_guidance_end),
            )
        else:
            say("mode      dry-run (depth maps only)")

        work.mkdir(parents=True, exist_ok=True)
        total = len(planned)
        grow_records: list[grow_mod.GrowStep] = []
        if grow and not dry_run:
            assert client_obj is not None and base_request is not None

            def report_step(step: grow_mod.GrowStep) -> None:
                say(
                    f"grow {step.index}/{total}  mode={step.mode}  "
                    f"gap {step.visible_gap * 100:4.1f}%  {step.seconds:4.1f}s"
                )

            baker, grow_records = grow_mod.grow(
                mesh,
                layout,
                client_obj,
                base_request,
                planned,
                denoise=float(grow_denoise),
                res=int(res),
                atlas=int(atlas),
                harmonize=bool(harmonize),
                progress=report_step,
            )
            for step in grow_records:
                timings.append(
                    ViewTiming(
                        index=step.index,
                        label=step.view.label,
                        generate_s=step.seconds,
                        coverage=baker.coverage(),
                    )
                )
            seed_count = sum(1 for step in grow_records if step.mode == "seed")
            grow_count = sum(1 for step in grow_records if step.mode == "grow")
            skip_count = sum(1 for step in grow_records if step.mode == "skip")
            say(
                f"grow  seed {seed_count}, grow {grow_count}, "
                f"skip {skip_count}"
            )
        else:
            baker = None if dry_run else UvBaker(mesh, layout, int(atlas))
        for index, view in enumerate(planned, 1):
            # A growth run already visited every camera; its per-step lines were
            # printed by ``report_step`` above.
            if grow and not dry_run:
                break
            timing = ViewTiming(index=index, label=view.label)

            render_started = time.perf_counter()
            render = render_view(mesh, view)
            timing.render_s = time.perf_counter() - render_started
            depth_image = as_controlnet_depth(render, float(depth_contrast))

            if dry_run or save_views:
                timing.depth_path = save_depth(view.label, depth_image)
                depth_paths.append(timing.depth_path)

            if verbose:
                covered_pct = 100.0 * float(np.count_nonzero(render.covered))
                covered_pct /= float(render.covered.size) or 1.0
                say(
                    f"         render {timing.render_s:5.2f}s  "
                    f"{view.width}x{view.height}  covered {covered_pct:5.1f}%"
                    + (
                        f"  depth -> {timing.depth_path}"
                        if timing.depth_path is not None
                        else ""
                    )
                )

            if dry_run:
                say(
                    f"[{index}/{total}] {view.label:<12} "
                    f"render {timing.render_s:5.1f}s  "
                    f"depth -> {timing.depth_path}"
                )
                timings.append(timing)
                continue

            ip_unit = (
                _ipadapter_unit(ip_module, ip_modules, ip_reference)
                if ip_adapter
                and ip_module is not None
                and ip_reference is not None
                else None
            )
            if resolved_mode == "img2img":
                # No ControlNet unit at all: the payload builder only emits the
                # ``alwayson_scripts.controlnet`` block when an image is set.
                init_image = as_controlnet_normals(render, space="view")
                if init_image.size != (int(res), int(res)):
                    init_image = init_image.resize(
                        (int(res), int(res)), Image.LANCZOS
                    )
                request = GenerationRequest(
                    prompt=effective_prompt,
                    negative_prompt=effective_negative,
                    steps=int(steps),
                    cfg_scale=float(cfg),
                    sampler_name=str(sampler),
                    scheduler_name=str(scheduler),
                    seed=seed,
                    width=int(res),
                    height=int(res),
                    init_image=init_image,
                    denoising_strength=float(denoise),
                    label=view.label,
                )
            else:
                request = GenerationRequest(
                    prompt=effective_prompt,
                    negative_prompt=effective_negative,
                    steps=int(steps),
                    cfg_scale=float(cfg),
                    sampler_name=str(sampler),
                    scheduler_name=str(scheduler),
                    seed=seed,
                    width=int(res),
                    height=int(res),
                    controlnet_image=depth_image,
                    controlnet_model=model,
                    controlnet_weight=float(control_weight),
                    controlnet_guidance_start=0.0,
                    controlnet_guidance_end=float(control_guidance_end),
                    label=view.label,
                    ip_adapter=ip_unit,
                )

            generate_started = time.perf_counter()
            result = client_obj.generate(request)  # type: ignore[union-attr]
            timing.generate_s = time.perf_counter() - generate_started
            if not getattr(result, "images", None):
                raise A1111Error(
                    f"the server returned no image for view {view.label!r}"
                )
            art = result.images[0]
            if ip_adapter and ip_reference is None:
                # The first view's art becomes the reference every following
                # view is conditioned on, keeping the material consistent.
                ip_reference = art

            if save_views:
                views_dir.mkdir(parents=True, exist_ok=True)
                timing.image_path = views_dir / f"{view.label}_art.png"
                art.save(timing.image_path, format="PNG")

            bake_started = time.perf_counter()
            mask = art_subject_mask(art) if art_mask else None
            newly = baker.add(  # type: ignore[union-attr]
                view,
                render,
                art,
                float(facing_power),
                art_mask=mask,
                harmonize=bool(harmonize),
            )
            timing.bake_s = time.perf_counter() - bake_started
            timing.coverage = baker.coverage()  # type: ignore[union-attr]
            lit = baker.last_lit_samples  # type: ignore[union-attr]
            rejected = baker.last_backdrop_rejected  # type: ignore[union-attr]
            rejected_pct = 100.0 * rejected / lit if lit else 0.0
            if art_mask and lit and rejected >= lit:
                warn(
                    f"view {view.label}: every lit texel sampled generated "
                    "backdrop, so the art mask rejected all of it; keeping "
                    "coverage from the other views"
                )
            if verbose:
                say(
                    f"         gen   {timing.generate_s:5.2f}s  "
                    f"bake  {timing.bake_s:5.2f}s  +{newly} texels  "
                    + (
                        f"art-mask rejected {rejected_pct:5.1f}% of lit texels"
                        if art_mask
                        else "art mask off"
                    )
                )

            say(
                f"[{index}/{total}] {view.label:<12} "
                f"gen {timing.generate_s:5.1f}s  "
                f"bake {timing.bake_s:5.1f}s  "
                f"coverage {timing.coverage * 100:5.1f}%"
            )
            timings.append(timing)

        if not dry_run:
            coverage_before_refine = baker.coverage()  # type: ignore[union-attr]
            if int(refine_passes) > 0 and base_request is not None:
                def report_pass(record: RefinePass) -> None:
                    gaps = (
                        record.gap.empty_fraction
                        + record.gap.low_confidence_fraction
                    )
                    say(
                        f"refine {record.index}/{int(refine_passes)}  "
                        f"gaps {gaps * 100:4.1f}%  "
                        f"gained {record.gained_fraction * 100:4.1f}%  "
                        f"{record.seconds:4.1f}s"
                    )

                refine_records = refine(
                    baker,  # type: ignore[arg-type]
                    mesh,
                    layout,
                    client_obj,
                    base_request,
                    passes=int(refine_passes),
                    res=int(res),
                    denoise=float(refine_denoise),
                    progress=report_pass,
                )

            seam_stats = _apply_seam_blend(
                baker,  # type: ignore[arg-type]
                enabled=bool(seam_blend),
                band_px=int(seam_band),
                say=say,
            )

            texture = baker.result(background=background, dilate_px=int(dilate))  # type: ignore[union-attr]
            if ao and baker is not None:
                ao_started = time.perf_counter()
                ao_map = bake_ao(
                    mesh,
                    layout,
                    res=int(ao_res),
                    strength=float(ao_strength),
                )
                if ao_map.shape[0] != texture.width:
                    ao_map = upsample_ao(ao_map, texture.width)
                texture = apply_ao(
                    texture,
                    ao_map,
                    # ``bake_ao`` already applied --ao-strength; applying it
                    # again here would compound the darkening.
                    strength=1.0,
                    coverage=baker.uv_covered_mask(),  # type: ignore[union-attr]
                )
                ao_seconds = time.perf_counter() - ao_started
                covered = np.asarray(baker.uv_covered_mask(), dtype=bool)  # type: ignore[union-attr]
                sample = ao_map[covered] if covered.any() else ao_map.reshape(-1)
                ao_stats = AoStats(
                    path=base.parent / f"{base.name}_AO.png",
                    minimum=float(sample.min()),
                    maximum=float(sample.max()),
                    mean=float(sample.mean()),
                    seconds=ao_seconds,
                )
                ao_stats.path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(
                    np.clip(np.rint(ao_map * 255.0), 0, 255).astype(np.uint8), "L"
                ).save(ao_stats.path, format="PNG")
                say(
                    f"ao        range {ao_stats.minimum:.2f}-"
                    f"{ao_stats.maximum:.2f}  mean {ao_stats.mean:.2f}  "
                    f"{ao_stats.seconds:.1f}s"
                )

            # Atlas-space repair runs on the finished atlas (after seam blend
            # and AO) and before any retopo, so a retopologised asset carries
            # the repaired texture.  It is img2img only: no depth, no geometry.
            if atlas_inpaint and baker is not None:
                assert client_obj is not None
                mode_name = str(atlas_inpaint_mode).strip().lower()
                if mode_name == "holes":
                    mask = build_atlas_mask(
                        baker,
                        low_confidence_ratio=0.0,
                        include_seams=False,
                    )
                else:
                    mask = build_atlas_mask(
                        baker,
                        include_seams=True,
                        seam_band_px=int(seam_band),
                    )
                inpaint_coverage_before = _texture_coverage(
                    texture, baker, background
                )
                texture, atlas_inpaint_stats = inpaint_atlas(
                    texture,
                    mask,
                    client_obj,
                    prompt=effective_prompt,
                    negative=effective_negative,
                    denoise=float(atlas_inpaint_denoise),
                    steps=int(steps),
                    cfg=float(cfg),
                    seed=seed,
                )
                inpaint_coverage_after = _texture_coverage(
                    texture, baker, background
                )
                say(
                    f"inpaint   {atlas_inpaint_stats.tiles} tile(s)  "
                    f"masked {atlas_inpaint_stats.masked_fraction * 100:.1f}% "
                    "of atlas  texture coverage "
                    f"{inpaint_coverage_before * 100:.1f}% -> "
                    f"{inpaint_coverage_after * 100:.1f}%  "
                    f"{atlas_inpaint_stats.seconds:.1f}s"
                )

            # Retopology is the last texture-touching stage: decimate, re-unwrap
            # and transfer the existing atlas.  Exports and previews below use
            # the low-poly mesh and its new layout.
            if int(retopo) > 0:
                target_faces = int(retopo)
                if target_faces >= mesh.face_count:
                    raise UsageError(
                        f"--retopo {target_faces} is not below the mesh's "
                        f"{mesh.face_count} faces; pass a smaller target"
                    )
                # A Poisson reconstruction is exactly the case where box
                # projection's overlapping islands duplicate texel writes
                # (measured 1.37-1.53x vs 1.00x on xatlas).  Prefer xatlas for
                # it, with a chart budget that scales with the new face count;
                # unwrap_mesh still falls back to box if xatlas fails.
                reconstruction = ingest.kind in {"splat", "points"}
                max_charts = (
                    max(200, target_faces // 20) if reconstruction else None
                )
                mesh, texture, layout, retopo_stats = retopo_mesh(
                    mesh,
                    texture,
                    layout,
                    target_faces=target_faces,
                    samples=int(retopo_samples),
                    atlas_size=int(atlas),
                    seed=seed,
                    unwrap_strategy="auto",
                    max_charts=max_charts,
                )
                say(_retopo_line(retopo_stats))

            texture_path = save_texture(texture, work / "atlas.png")
            coverage = baker.coverage()  # type: ignore[union-attr]

            # ``load_mesh`` normalised the model to a unit sphere; exports must
            # use the original coordinates so the asset drops back into the
            # scene at the right scale.
            export_mesh = dataclasses.replace(
                mesh, vertices=denormalize_vertices(mesh.vertices, mesh)
            )
            if fmt in ("glb", "both"):
                outputs.append(
                    export_glb(
                        export_mesh,
                        texture,
                        layout,
                        base.parent / f"{base.name}.glb",
                    )
                )
            if fmt in ("obj", "both"):
                outputs.append(
                    export_obj(export_mesh, texture, layout, base.parent, base.name)
                )

            # Preview/PBR/UDIM side-cars all read the *final* atlas, after the
            # refine loop has done its passes.
            base.parent.mkdir(parents=True, exist_ok=True)
            if preview:
                orbit = preview_mod.render_orbit(
                    mesh,
                    texture,
                    layout,
                    n=PREVIEW_VIEWS,
                    res=PREVIEW_RES,
                )
                sheet = preview_mod.contact_sheet(orbit)
                preview_path = base.parent / f"{base.name}_preview.png"
                sheet.save(preview_path, format="PNG")
            if preview_gif:
                gif_path = preview_mod.turntable(
                    mesh,
                    texture,
                    layout,
                    frames=TURNTABLE_FRAMES,
                    res=TURNTABLE_RES,
                    duration_ms=TURNTABLE_DURATION_MS,
                    out_path=base.parent / f"{base.name}_turntable.gif",
                )
            if pbr:
                pbr_paths = export_pbr_maps(
                    derive_pbr_maps(texture), base.parent, base.name
                )
            if udim_files:
                udim_paths = export_udim_files(
                    mesh, texture, layout, base.parent, base.name
                )
    except BaseException:
        if work.exists():
            print(
                f"intermediate files kept in {work}", file=stderr
            )
        raise
    finally:
        if owns_client and client_obj is not None:
            close = getattr(client_obj, "close", None)
            if close is not None:
                close()

    elapsed = time.perf_counter() - started
    work_kept = keep

    # -- summary -----------------------------------------------------------
    say("")
    if dry_run:
        say("summary")
        say(f"  seed      {seed} ({seed_source})")
        say(
            f"  views     {len(timings)} depth map(s) rendered, "
            "no generation (--dry-run)"
        )
        for path in depth_paths:
            say(f"  depth     {path}  ({_fmt_size(path)})")
    else:
        if grow:
            say("timings   printed per growth step (--grow)")
        else:
            say("timings")
            for timing in timings:
                say(
                    f"  {timing.label:<12} "
                    f"gen {timing.generate_s:5.1f}s  "
                    f"bake {timing.bake_s:5.1f}s  "
                    f"coverage {timing.coverage * 100:5.1f}%"
                )
        say("")
        say("summary")
        say(f"  seed      {seed} ({seed_source})")
        if mode_summary:
            say(f"  {mode_summary}")
        say(
            f"  {'bake coverage' if atlas_inpaint_stats is not None else 'coverage'}  "
            f"{coverage * 100:.1f}% of the UV atlas "
            f"(estimated {estimated * 100:.1f}% of the surface seen)"
            + (
                "; atlas inpaint does not change it - see texture coverage above"
                if atlas_inpaint_stats is not None
                else ""
            )
        )
        if coverage_before_refine is not None and int(refine_passes) > 0:
            say(
                f"  refine    {len(refine_records)} pass(es), coverage "
                f"{coverage_before_refine * 100:.1f}% -> {coverage * 100:.1f}%"
            )
        if art_mask and baker is not None and baker.lit_samples:  # type: ignore[union-attr]
            rejected_pct = (
                100.0
                * baker.rejected_backdrop  # type: ignore[union-attr]
                / baker.lit_samples  # type: ignore[union-attr]
            )
            say(
                f"  art mask  {rejected_pct:.1f}% of lit texel samples rejected "
                "as generated backdrop"
            )
        if texture is not None and texture_path is not None:
            say(
                f"  atlas     {texture.width}x{texture.height} -> "
                f"{texture_path}  ({_fmt_size(texture_path)})"
            )
        if ao_stats is not None and ao_stats.path is not None:
            say(
                f"  ao        {ao_stats.path}  ({_fmt_size(ao_stats.path)})  "
                f"mean {ao_stats.mean:.2f}"
            )
        if atlas_inpaint_stats is not None:
            say(
                f"  inpaint   {atlas_inpaint_stats.tiles} tile(s), "
                f"masked {atlas_inpaint_stats.masked_fraction * 100:.1f}% of "
                "atlas, texture coverage "
                f"{(inpaint_coverage_before or 0.0) * 100:.1f}% -> "
                f"{(inpaint_coverage_after or 0.0) * 100:.1f}%"
            )
        if retopo_stats is not None:
            say(
                f"  retopo    {retopo_stats.faces_before:,} -> "
                f"{retopo_stats.faces_after:,} faces, "
                f"{retopo_stats.charts} charts, {retopo_stats.seconds:.1f}s "
                f"({retopo_stats.strategy} unwrap)"
            )
        for path in outputs:
            extra = ""
            if path.suffix.lower() == ".obj":
                extra = f"  (+ {path.stem}.mtl, {path.stem}.png)"
            say(f"  output    {path}  ({_fmt_size(path)}){extra}")
        if preview_path is not None:
            say(f"  preview   {preview_path}  ({_fmt_size(preview_path)})")
        if gif_path is not None:
            say(f"  gif       {gif_path}  ({_fmt_size(gif_path)})")
        for path in pbr_paths:
            say(f"  pbr       {path}  ({_fmt_size(path)})")
        for path in udim_paths:
            say(f"  udim      {path}  ({_fmt_size(path)})")
    if work_kept:
        say(f"  work      {work} (kept)")
    say(f"  elapsed   {elapsed:.1f}s")
    say("")

    if not work_kept:
        shutil.rmtree(work, ignore_errors=True)

    return RunResult(
        mesh_path=mesh_path,
        prompt=str(prompt),
        seed=seed,
        seed_source=seed_source,
        views=timings,
        coverage=coverage,
        estimated_coverage=estimated,
        tile_count=layout.tile_count,
        outputs=outputs,
        depth_paths=depth_paths,
        texture=texture,
        texture_path=texture_path,
        work_dir=work,
        work_dir_kept=work_kept,
        elapsed_s=elapsed,
        dry_run=bool(dry_run),
        checkpoint=checkpoint,
        controlnet_model=model,
        mode=resolved_mode,
        denoise=float(denoise),
        probe=probe_result,
        format=fmt,
        atlas_size=int(atlas),
        effective_prompt=effective_prompt,
        refine_passes=refine_records,
        coverage_before_refine=coverage_before_refine,
        preview_path=preview_path,
        gif_path=gif_path,
        pbr_paths=pbr_paths,
        udim_paths=udim_paths,
        baker=baker,
        grow_steps=grow_records,
        seam=seam_stats,
        ao=ao_stats,
        retopo=retopo_stats,
        atlas_inpaint=atlas_inpaint_stats,
        texture_coverage_before_inpaint=inpaint_coverage_before,
        texture_coverage_after_inpaint=inpaint_coverage_after,
        auto_prompt_used=auto_used,
        ingest=ingest,
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the CLI, returning the process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help / --version / argparse errors
        code = exc.code
        if isinstance(code, int):
            return code
        return 0 if code is None else 1

    try:
        run_texture(
            args.mesh,
            args.prompt,
            negative=args.negative,
            output=args.output,
            format=args.format,
            views=args.views,
            target_coverage=args.target_coverage,
            res=args.res,
            atlas=args.atlas,
            unwrap=args.unwrap,
            unwrap_strategy=args.unwrap_strategy,
            splat_depth=args.splat_depth,
            splat_points=args.splat_points,
            splat_opacity_min=args.splat_opacity_min,
            retopo=args.retopo,
            retopo_samples=args.retopo_samples,
            atlas_inpaint=args.atlas_inpaint,
            atlas_inpaint_denoise=args.atlas_inpaint_denoise,
            atlas_inpaint_mode=args.atlas_inpaint_mode,
            steps=args.steps,
            cfg=args.cfg,
            sampler=args.sampler,
            scheduler=args.scheduler,
            seed=args.seed,
            control_weight=args.control_weight,
            control_guidance_end=args.control_guidance_end,
            controlnet_model=args.controlnet_model,
            mode=args.mode,
            denoise=args.denoise,
            refine_passes=args.refine,
            refine_denoise=args.refine_denoise,
            seam_blend=args.seam_blend,
            seam_band=args.seam_band,
            harmonize=args.harmonize,
            ao=args.ao,
            ao_res=args.ao_res,
            ao_strength=args.ao_strength,
            auto_prompt=args.auto_prompt,
            grow=args.grow,
            grow_denoise=args.grow_denoise,
            style=args.style,
            style_lock=args.style_lock,
            preview=args.preview,
            preview_gif=args.preview_gif,
            pbr=args.pbr,
            udim_files=args.udim_files,
            ip_adapter=args.ip_adapter,
            probe=args.probe,
            require_controlnet=args.require_controlnet,
            facing_power=args.facing_power,
            dilate=args.dilate,
            depth_contrast=args.depth_contrast,
            art_mask=args.art_mask,
            host=args.host,
            port=args.port,
            timeout=args.timeout,
            work_dir=args.work_dir,
            keep_work=args.keep_work,
            save_views=args.save_views,
            dry_run=args.dry_run,
            background=args.background,
            verbose=args.verbose,
        )
    except (GeometryError, IngestError, UvLayoutError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except A1111Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        print(f"unexpected error: {exc}", file=sys.stderr)
        if getattr(args, "verbose", False):
            traceback.print_exc()
        else:
            print("re-run with -v/--verbose for a traceback", file=sys.stderr)
        return 1
    return 0
