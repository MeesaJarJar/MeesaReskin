"""Shared data contracts for spz_tex.

Every module in this package imports its data structures from here.  These are
deliberately plain dataclasses (no behaviour) so that the individual pipeline
stages can be implemented, mocked and unit-tested independently.

Coordinate conventions
----------------------
World space is right-handed, Y-up (glTF convention).  ``mesh.vertices`` are in
world space already: ``geometry.load_mesh`` applies any node transform and
normalises the model to a unit bounding sphere centred on the origin, so every
downstream stage can assume a model roughly 2.0 units wide centred at (0, 0, 0).

Matrices are stored row-major as ``np.ndarray`` of shape (4, 4) and are applied
to **column** vectors, i.e. ``clip = proj @ view @ vec4(world)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass
class MeshData:
    """A triangle mesh with per-vertex attributes.

    ``geometry.load_mesh`` is responsible for unwelding vertices at UV seams so
    that UVs can always be treated as *per-vertex* (shape ``(V, 2)``).  This
    keeps every rasteriser simple: no corner-index indirection is needed.

    Attributes
    ----------
    vertices:
        ``(V, 3)`` float32 world-space positions.
    faces:
        ``(F, 3)`` int32 indices into ``vertices`` / ``uvs`` / ``normals``.
    uvs:
        ``(V, 2)`` float32 texture coordinates.  Values may fall outside
        ``[0, 1]`` for UDIM-tiled models; see :class:`UvLayout`.
    normals:
        ``(V, 3)`` float32 unit normals.  Authored source normals are preserved
        (un-welding at hard edges creates the extra vertices they need); a
        source without normals gets crease-aware area-weighted normals.  See
        :func:`spz_tex.geometry.load_mesh`.
    source_path:
        Original file, for error messages and default output naming.
    name:
        Base name used for exports (``foo.obj`` -> ``"foo"``).
    original_bytes:
        Verbatim bytes of the input file when it was loaded, or ``None``.
        Mirrors StableProjectorz's ``_modelBytesCache`` so we can re-emit an
        unmodified file when no texels changed.
    """

    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    normals: np.ndarray
    source_path: Path | None = None
    name: str = "model"
    original_bytes: bytes | None = None

    # -- convenience ------------------------------------------------------
    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    def transformed(self, matrix: np.ndarray) -> "MeshData":
        """Return a copy with vertices/normals pushed through a 4x4 matrix."""
        m = np.asarray(matrix, dtype=np.float64)
        v = np.asarray(self.vertices, dtype=np.float64)
        v = (m[:3, :3] @ v.T).T + m[:3, 3]
        n = (m[:3, :3] @ np.asarray(self.normals, dtype=np.float64).T).T
        lengths = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(lengths, 1e-12)
        return MeshData(
            vertices=v.astype(np.float32),
            faces=self.faces,
            uvs=self.uvs,
            normals=n.astype(np.float32),
            source_path=self.source_path,
            name=self.name,
            original_bytes=self.original_bytes,
        )


class UvLayoutError(ValueError):
    """Raised when a mesh's UV set cannot be laid out into an atlas."""


@dataclass
class UvLayout:
    """Mapping from UV space to a single square texture atlas.

    A model with UVs inside ``[0, 1]`` gets one tile.  A UDIM model (tiles
    1001, 1002, ...) gets a grid of tiles, mirroring StableProjectorz's
    ``RenderUdims`` abstraction (one slice per UDIM tile).

    Attributes
    ----------
    tile_origin:
        ``(norm_offset_x, norm_offset_y)`` in atlas-normalised ``[0, 1]``
        space for each tile index; index ``0`` is the base tile.
    tile_uv_ranges:
        ``(u_min, v_min, u_max, v_max)`` in *model* UV space per tile.
    tile_indices:
        The UDIM numbers (1001, 1002, ...) per tile, for display only.
    grid:
        ``(columns, rows)`` of the atlas grid.
    udim:
        True when more than one tile is present.
    """

    tile_origin: np.ndarray
    tile_uv_ranges: np.ndarray
    tile_indices: list[int]
    grid: tuple[int, int]

    @property
    def udim(self) -> bool:
        return len(self.tile_indices) > 1

    @property
    def tile_count(self) -> int:
        return len(self.tile_indices)

    def map_uv(self, uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map model UVs into atlas-normalised ``[0, 1]`` space.

        Returns ``(atlas_uv, tile_index)`` where ``atlas_uv`` is ``(N, 2)``
        float32 inside ``[0, 1]`` and ``tile_index`` is ``(N,)`` int32.
        """
        raise NotImplementedError("implemented in geometry.py")


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


@dataclass
class ViewSpec:
    """A single camera used to generate and project one image."""

    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov_y_deg: float
    near: float
    far: float
    width: int
    height: int
    view: np.ndarray = field(default=None)   # (4, 4) world -> camera
    proj: np.ndarray = field(default=None)   # (4, 4) camera -> clip

    @property
    def view_proj(self) -> np.ndarray:
        return self.proj @ self.view

    @property
    def label(self) -> str:
        """Short human-readable name, e.g. ``"az315_el20"``."""
        return getattr(self, "_label", "view")

    def with_label(self, label: str) -> "ViewSpec":
        self._label = label
        return self


# ---------------------------------------------------------------------------
# Render targets
# ---------------------------------------------------------------------------


@dataclass
class ViewRender:
    """Per-pixel geometry buffers produced by :func:`renderer.render_view`.

    ``depth`` uses StableProjectorz's encoding: 0.0 at the near plane, 1.0 at
    the far plane, **linear in world distance** (not clip-space z).  That is
    what A1111's depth ControlNet expects and what we invert to recover world
    position for the bake.
    """

    depth: np.ndarray       # (H, W) float32, 0..1 linear
    covered: np.ndarray     # (H, W) bool
    normals: np.ndarray     # (H, W, 3) float32 world-space unit normals
    world_pos: np.ndarray   # (H, W, 3) float32 world-space positions

    @property
    def height(self) -> int:
        return int(self.depth.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth.shape[1])

    # NOTE: the 8-bit ControlNet conditioning image is produced by
    # ``renderer.as_controlnet_depth(render)``.  StableProjectorz ships a plain
    # linear ramp plus a near-plane-contrasted variant
    # (``Depth_Contrast_Helper``); ControlNet was trained on the plain ramp, so
    # that is the default.


# ---------------------------------------------------------------------------
# Generated art
# ---------------------------------------------------------------------------


@dataclass
class GenerationRequest:
    """Everything needed to ask A1111 for one depth-conditioned image.

    ``mask`` turns an ``img2img`` request into a true inpainting request: it is
    the white-on-black image-space mask A1111 expects in ``payload["mask"]``
    (see :func:`spz_tex.payload.build_img2img_payload`).  ``None`` means plain
    img2img and leaves the payload byte-identical to the pre-inpainting form.

    ``ip_adapter`` is the optional second sd-webui-controlnet unit documented
    by :func:`spz_tex.payload.ipadapter_unit`; ``None`` omits it entirely.
    """

    prompt: str
    negative_prompt: str = ""
    steps: int = 28
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M"
    scheduler_name: str = "Karras"
    seed: int = -1
    width: int = 1024
    height: int = 1024
    controlnet_image: "Image.Image | None" = None
    controlnet_model: str | None = None
    controlnet_weight: float = 0.85
    controlnet_guidance_start: float = 0.0
    controlnet_guidance_end: float = 1.0
    init_image: "Image.Image | None" = None
    denoising_strength: float = 1.0
    label: str = "view"
    ip_adapter: dict[str, Any] | None = None
    mask: Image.Image | None = None


@dataclass
class GenerationResult:
    """Images returned by A1111 for one request."""

    images: list["Image.Image"]
    seed: int
    info: dict
    label: str = "view"
