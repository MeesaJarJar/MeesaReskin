"""Swap the base-colour texture inside an existing GLB without touching its rig.

The normal ``spz-tex`` export path writes a *static* mesh: the glTF exporter
builds fresh nodes, accessors and one material, so a skinned input loses its
skeleton and every animation clip.  For rigged assets the useful operation is
different: bake a texture in the model's **existing** UV layout, then splice
just the PNG into the original container.

:func:`replace_texture` does exactly that.  It loads the GLB with
``pygltflib``, appends the new PNG as a fresh bufferView at the end of the BIN
chunk (existing views and their byte offsets are left untouched), repoints
``images[image_index]`` at it and writes the container back.  Every node,
skin, joint, animation channel, accessor and material assignment is preserved
verbatim, and the result is re-parsed and checked before the function returns.

Only the 12-byte PNG signature and the IHDR chunk are validated; re-encoding
is deliberately avoided so the baked pixels reach the GPU unchanged.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pygltflib import GLTF2, Accessor, BufferView

from .uv_project import project_uvs

__all__ = ["add_uvs", "attach_texture", "replace_texture"]

#: GLB container magic plus the only chunk types this module emits.
_GLB_MAGIC = b"glTF"
_JSON_CHUNK = b"JSON"
_BIN_CHUNK = b"BIN\x00"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class GlbTextureError(ValueError):
    """Raised when the GLB or the replacement PNG cannot be used."""


# ---------------------------------------------------------------------------
# container helpers
# ---------------------------------------------------------------------------


def _read_png(path: Path) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise GlbTextureError(f"cannot read PNG {path}: {exc}") from exc
    if not data.startswith(_PNG_MAGIC):
        raise GlbTextureError(f"{path} is not a PNG (bad signature)")
    if len(data) < 33 or data[12:16] != b"IHDR":
        raise GlbTextureError(f"{path} is not a PNG (missing IHDR)")
    return data


def _load_glb(path: Path) -> tuple[GLTF2, bytes]:
    try:
        gltf = GLTF2().load(str(path))
    except Exception as exc:  # pygltflib raises a variety of parser errors
        raise GlbTextureError(f"cannot parse GLB {path}: {exc}") from exc
    blob = gltf.binary_blob()
    if blob is None:
        raise GlbTextureError(f"{path} has no BIN chunk (not a binary GLB)")
    return gltf, bytes(blob)


def _write_glb(gltf: GLTF2, blob: bytes, path: Path) -> None:
    """Serialise ``gltf`` + ``blob`` as GLB, preserving every view offset.

    ``GLTF2.save()`` repacks the buffer, which rewrites the byte offset of
    every bufferView.  That is valid glTF but it is not what "append one image"
    should do, so the container is assembled here instead: the caller passes
    the *complete* BIN payload (original bytes followed by the appended PNG)
    and the JSON chunk is the only part that changes.
    """
    gltf.buffers[0].byteLength = len(blob)
    json_bytes = gltf.gltf_to_json(separators=(",", ":"), indent=None).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    bin_bytes = blob + b"\x00" * (-len(blob) % 4)

    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = _GLB_MAGIC + struct.pack("<II", 2, total)
    chunks = (
        struct.pack("<I", len(json_bytes))
        + _JSON_CHUNK
        + json_bytes
        + struct.pack("<I", len(bin_bytes))
        + _BIN_CHUNK
        + bin_bytes
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(header)
            fh.write(chunks)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_glb_chunks(path: Path) -> tuple[dict[str, Any], bytes]:
    """Minimal, dependency-free GLB re-parse used for post-write verification."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != _GLB_MAGIC:
        raise GlbTextureError(f"{path} is not a GLB after writing")
    version, total = struct.unpack_from("<II", raw, 4)
    if version != 2 or total != len(raw):
        raise GlbTextureError(
            f"{path} has inconsistent GLB header (version {version}, "
            f"declared {total} bytes, actual {len(raw)})"
        )
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    if json_type != _JSON_CHUNK:
        raise GlbTextureError(f"{path} first chunk is not JSON")
    json_start = 20
    document = json.loads(raw[json_start : json_start + json_len].decode("utf-8"))
    bin_start = json_start + json_len + 8
    return document, raw[bin_start:]


# ---------------------------------------------------------------------------
# accessor / BIN helpers shared by the additive operations
# ---------------------------------------------------------------------------

#: glTF componentType -> numpy dtype (all GLB payloads are little-endian).
_COMPONENT_DTYPES: dict[int, str] = {
    5120: "<i1",
    5121: "<u1",
    5122: "<i2",
    5123: "<u2",
    5125: "<u4",
    5126: "<f4",
}

_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_accessor(gltf: GLTF2, blob: bytes, index: int) -> np.ndarray:
    """Decode one (non-sparse) accessor into an ``(count, components)`` array."""
    if not (0 <= index < len(gltf.accessors)):
        raise GlbTextureError(f"accessor {index} is out of range")
    accessor = gltf.accessors[index]
    if accessor.bufferView is None:
        raise GlbTextureError(
            f"accessor {index} has no bufferView (sparse accessors are not supported)"
        )
    if accessor.componentType not in _COMPONENT_DTYPES:
        raise GlbTextureError(
            f"accessor {index} has unsupported componentType {accessor.componentType}"
        )
    if accessor.type not in _TYPE_COMPONENTS:
        raise GlbTextureError(f"accessor {index} has unsupported type {accessor.type}")

    view = gltf.bufferViews[accessor.bufferView]
    components = _TYPE_COMPONENTS[accessor.type]
    dtype = np.dtype(_COMPONENT_DTYPES[accessor.componentType])
    item_size = dtype.itemsize * components
    stride = int(view.byteStride or item_size)
    start = int(view.byteOffset or 0) + int(accessor.byteOffset or 0)
    count = int(accessor.count)
    if count == 0:
        return np.empty((0, components), dtype=dtype)
    end = start + stride * (count - 1) + item_size
    if start < 0 or end > len(blob):
        raise GlbTextureError(
            f"accessor {index} points outside the BIN chunk ({end} > {len(blob)})"
        )

    if stride == item_size:
        return np.frombuffer(
            blob, dtype=dtype, count=count * components, offset=start
        ).reshape(count, components).copy()

    raw = np.frombuffer(blob, dtype=np.uint8)
    rows = np.lib.stride_tricks.as_strided(
        raw[start:], shape=(count, item_size), strides=(stride, 1), writeable=False
    )
    return np.ascontiguousarray(rows).view(dtype).reshape(count, components).copy()


def _append_view(
    gltf: GLTF2, blob: bytes, data: bytes, *, target: int | None = None
) -> tuple[bytes, int]:
    """Append ``data`` to the BIN payload and register a 4-byte aligned view."""
    padding = -len(blob) % 4
    new_blob = blob + b"\x00" * padding
    offset = len(new_blob)
    new_blob += data
    gltf.bufferViews.append(
        BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target)
    )
    return new_blob, len(gltf.bufferViews) - 1


def _attributes_dict(primitive) -> dict[str, int]:
    attributes = primitive.attributes
    values = getattr(attributes, "__dict__", None)
    if values is None:  # pragma: no cover - pygltflib implementation detail
        values = {key: getattr(attributes, key) for key in dir(attributes)}
    return {
        key: value
        for key, value in values.items()
        if not key.startswith("_") and isinstance(value, (int, np.integer))
    }


def _box_cells(positions: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Dominant box cell per vertex, using the same rule as ``uv_project._box``."""
    length = np.linalg.norm(direction, axis=1)
    usable = length > 1e-9
    unit = np.zeros_like(direction)
    unit[usable] = direction[usable] / length[usable, None]
    axis = np.argmax(np.abs(unit), axis=1)
    sign = (unit[np.arange(unit.shape[0]), axis] < 0.0).astype(np.int64)
    return axis * 2 + sign


def _edge_disagreement(
    positions: np.ndarray, normals: np.ndarray, indices: np.ndarray | None
) -> float | None:
    """Fraction of mesh edges whose two vertices land in different box cells.

    A sane normal field only changes cell across the (1-D) silhouette and the
    45-degree diagonals, so the fraction stays small.  A field where adjacent
    normals disagree at random -- an asset authored per-face and then welded, or
    one whose normals were never smoothed -- pushes this above ~0.5 and would
    smear half the surface across cell boundaries.  Only used to decide whether
    the normal-based axes are trustworthy; the UVs themselves are always the
    projection of real positions.
    """
    if indices is None or indices.size < 3:
        return None
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if triangles.size == 0 or triangles.max(initial=-1) >= positions.shape[0]:
        return None
    edges = np.sort(
        np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0
        ),
        axis=1,
    )
    edges = np.unique(edges, axis=0)
    cells = _box_cells(positions, normals)
    if edges.size == 0:
        return None
    return float(np.mean(cells[edges[:, 0]] != cells[edges[:, 1]]))


#: Above this fraction of conflicting edges the authored normals are treated as
#: unusable for cell selection and the position fallback is used instead.
_NORMAL_AXIS_MAX_DISAGREEMENT = 0.25

#: A correct packed box map of a closed surface covers roughly the atlas once
#: (total unsigned UV area ~1).  Values far above this mean triangles are
#: spanning several cells; the per-vertex map cannot split them, so ``add_uvs``
#: falls back to the continuous planar layout instead.
_BOX_MAX_UV_AREA = 2.0

#: No single triangle in a valid packed box map can exceed one cell (1/6 of the
#: square); anything larger means it spans a cell gap.
_BOX_MAX_TRIANGLE_UV_AREA = 0.17


def _geometric_normals(
    positions: np.ndarray, indices: np.ndarray | None
) -> np.ndarray:
    """Area-weighted vertex normals from the triangle fan (geometry only)."""
    normals = np.zeros((positions.shape[0], 3), dtype=np.float64)
    if indices is None:
        return normals
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if triangles.size == 0 or triangles.max(initial=-1) >= positions.shape[0]:
        return normals
    corner = positions[triangles].astype(np.float64)
    face = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    np.add.at(normals, triangles.reshape(-1), np.repeat(face, 3, axis=0))
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-12)


def _uv_triangle_area(
    uv: np.ndarray, indices: np.ndarray | None
) -> tuple[float, float] | None:
    """Total and maximum unsigned UV triangle area (``None`` if unindexed)."""
    if indices is None:
        return None
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if triangles.size == 0 or triangles.max(initial=-1) >= uv.shape[0]:
        return None
    corner = uv[triangles].astype(np.float64)
    area = 0.5 * np.abs(
        (corner[:, 1, 0] - corner[:, 0, 0]) * (corner[:, 2, 1] - corner[:, 0, 1])
        - (corner[:, 2, 0] - corner[:, 0, 0]) * (corner[:, 1, 1] - corner[:, 0, 1])
    )
    return float(area.sum()), float(area.max(initial=0.0))


# ---------------------------------------------------------------------------
# structural snapshot / verification
# ---------------------------------------------------------------------------


def _primitive_counts(gltf: GLTF2) -> list[tuple[int, int, int | None]]:
    counts: list[tuple[int, int, int | None]] = []
    for mesh in gltf.meshes:
        for prim in mesh.primitives:
            positions = gltf.accessors[prim.attributes.POSITION].count
            if prim.indices is None:
                triangles = positions // 3
            else:
                index_accessor = gltf.accessors[prim.indices]
                triangles = index_accessor.count // 3
            counts.append((positions, triangles, prim.material))
    return counts


def _snapshot(gltf: GLTF2) -> dict[str, Any]:
    """Everything a texture swap must not change."""
    return {
        "nodes": [node.name for node in gltf.nodes],
        "node_count": len(gltf.nodes),
        "skins": [
            {"name": skin.name, "joints": list(skin.joints), "skeleton": skin.skeleton}
            for skin in gltf.skins
        ],
        "animations": [
            {
                "name": anim.name,
                "channels": [
                    (ch.sampler, ch.target.node, ch.target.path) for ch in anim.channels
                ],
                "samplers": [
                    (s.input, s.output, s.interpolation) for s in anim.samplers
                ],
            }
            for anim in gltf.animations
        ],
        "primitives": _primitive_counts(gltf),
        "materials": [
            {
                "name": mat.name,
                "base_color": None
                if mat.pbrMetallicRoughness is None
                or mat.pbrMetallicRoughness.baseColorTexture is None
                else mat.pbrMetallicRoughness.baseColorTexture.index,
            }
            for mat in gltf.materials
        ],
        "accessors": [
            (acc.componentType, acc.count, acc.type, acc.bufferView)
            for acc in gltf.accessors
        ],
    }


def _verify(
    out_path: Path,
    png: bytes,
    before: dict[str, Any],
    image_index: int,
    material: int | None,
) -> dict[str, int]:
    document, blob = _read_glb_chunks(out_path)

    images = document.get("images") or []
    if not images:
        raise GlbTextureError("written GLB has no images")
    view_index = images[image_index].get("bufferView")
    if view_index is None:
        raise GlbTextureError("written GLB image has no bufferView")
    views = document.get("bufferViews") or []
    view = views[view_index]
    start = int(view.get("byteOffset") or 0)
    end = start + int(view["byteLength"])
    if blob[start:end] != png:
        raise GlbTextureError(
            "written GLB image bufferView does not resolve to the new PNG bytes"
        )
    if images[image_index].get("mimeType") != "image/png":
        raise GlbTextureError("written GLB image mimeType is not image/png")
    if images[image_index].get("uri") is not None:
        raise GlbTextureError("written GLB image still carries a uri")

    gltf = GLTF2().load(str(out_path))
    after = _snapshot(gltf)

    for key in ("nodes", "node_count", "skins", "animations", "accessors"):
        if after[key] != before[key]:
            raise GlbTextureError(f"texture swap changed {key}")
    if after["primitives"] != before["primitives"]:
        raise GlbTextureError("texture swap changed mesh vertex/triangle counts")
    if material is None and after["materials"] != before["materials"]:
        raise GlbTextureError("texture swap changed material assignments")
    if material is not None:
        texture_index = after["materials"][material]["base_color"]
        if texture_index is None:
            raise GlbTextureError("requested material has no baseColorTexture")
        texture = gltf.textures[texture_index]
        if texture.source != image_index:
            raise GlbTextureError(
                "requested material does not reference the replaced image"
            )

    return {
        "animations": len(gltf.animations),
        "skins": len(gltf.skins),
        "bytes_in": 0,  # filled by the caller
        "bytes_out": out_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def replace_texture(
    glb_in: str | Path,
    png_in: str | Path,
    glb_out: str | Path,
    *,
    image_index: int = 0,
    material: int | None = None,
) -> dict:
    """Replace one embedded image in ``glb_in`` with ``png_in``.

    Parameters
    ----------
    glb_in, png_in, glb_out:
        Paths.  ``glb_in`` is read-only; ``glb_out`` is written atomically.
    image_index:
        Index into the glTF ``images`` array.  Must already exist.
    material:
        Optional material index that should use the replaced image.  When
        given, that material's ``baseColorTexture`` is pointed at a texture
        whose ``source`` is ``image_index`` (a texture entry is added only if
        none references it).  ``None`` leaves every material assignment as
        authored, which is what an in-place skin swap wants.

    Returns
    -------
    dict
        ``{"animations", "skins", "bytes_in", "bytes_out"}`` measured on the
        written file, so a caller can quote them without re-opening it.
    """
    src = Path(glb_in)
    dst = Path(glb_out)
    if not src.is_file():
        raise GlbTextureError(f"GLB not found: {src}")
    if material is not None and material < 0:
        raise GlbTextureError("material index must be >= 0")

    png = _read_png(Path(png_in))
    gltf, blob = _load_glb(src)

    if not gltf.images:
        raise GlbTextureError(f"{src} has no images to replace")
    if not (0 <= image_index < len(gltf.images)):
        raise GlbTextureError(
            f"{src} has {len(gltf.images)} image(s); image_index {image_index} "
            "is out of range"
        )
    if not gltf.buffers:
        raise GlbTextureError(f"{src} has no buffers")
    if len(gltf.buffers) != 1:
        raise GlbTextureError(
            f"{src} has {len(gltf.buffers)} buffers; only single-buffer GLBs are supported"
        )

    before = _snapshot(gltf)

    # Append only: align the start of the PNG to 4 bytes and keep every
    # existing byte-identical, so accessor offsets stay valid untouched.
    padding = -len(blob) % 4
    new_offset = len(blob) + padding
    new_blob = blob + b"\x00" * padding + png
    gltf.bufferViews.append(
        BufferView(buffer=0, byteOffset=new_offset, byteLength=len(png))
    )
    view_index = len(gltf.bufferViews) - 1

    image = gltf.images[image_index]
    image.bufferView = view_index
    image.mimeType = "image/png"
    image.uri = None

    if material is not None:
        if not (0 <= material < len(gltf.materials)):
            raise GlbTextureError(
                f"{src} has {len(gltf.materials)} material(s); material "
                f"{material} is out of range"
            )
        texture_index = next(
            (i for i, tex in enumerate(gltf.textures) if tex.source == image_index),
            None,
        )
        if texture_index is None:
            from pygltflib import Texture

            gltf.textures.append(Texture(source=image_index, sampler=None))
            texture_index = len(gltf.textures) - 1
        pbr = gltf.materials[material].pbrMetallicRoughness
        if pbr is None:
            from pygltflib import PbrMetallicRoughness

            pbr = PbrMetallicRoughness()
            gltf.materials[material].pbrMetallicRoughness = pbr
        from pygltflib import TextureInfo

        pbr.baseColorTexture = TextureInfo(index=texture_index, texCoord=0)

    _write_glb(gltf, new_blob, dst)

    try:
        result = _verify(dst, png, before, image_index, material)
    except BaseException:
        # Never leave a half-valid asset behind that looks usable.
        try:
            dst.unlink()
        except OSError:
            pass
        raise
    result["bytes_in"] = src.stat().st_size
    return result


def _verify_uvs(
    out_path: Path,
    before: dict[str, Any],
    before_attributes: list[dict[str, int]],
    expected: list[dict[str, Any]],
    original_blob: bytes,
    force_uv: bool,
) -> dict[str, int]:
    """Re-parse the written GLB and prove only ``TEXCOORD_0`` changed."""
    gltf = GLTF2().load(str(out_path))
    after = _snapshot(gltf)

    for key in ("nodes", "node_count", "skins", "animations", "primitives"):
        if after[key] != before[key]:
            raise GlbTextureError(f"UV projection changed {key}")
    if after["accessors"][: len(before["accessors"])] != before["accessors"]:
        raise GlbTextureError("UV projection modified an existing accessor")
    if len(after["accessors"]) != len(before["accessors"]) + len(expected):
        raise GlbTextureError("UV projection added an unexpected number of accessors")

    document, blob = _read_glb_chunks(out_path)
    if blob[: len(original_blob)] != original_blob:
        raise GlbTextureError("UV projection rewrote the existing BIN payload")
    views = document.get("bufferViews") or []
    if len(views) != len(before.get("views", [])) + len(expected):
        raise GlbTextureError("UV projection added an unexpected number of bufferViews")

    primitives = [
        (mesh_index, prim_index)
        for mesh_index, mesh in enumerate(gltf.meshes)
        for prim_index in range(len(mesh.primitives))
    ]
    for (mesh_index, prim_index), old_attributes, item in zip(
        primitives, before_attributes, expected, strict=True
    ):
        primitive = gltf.meshes[mesh_index].primitives[prim_index]
        new_attributes = _attributes_dict(primitive)
        if new_attributes.get("TEXCOORD_0") != item["accessor"]:
            raise GlbTextureError(
                f"primitive {mesh_index}/{prim_index} does not reference the new UV accessor"
            )
        for key, value in old_attributes.items():
            if key == "TEXCOORD_0" and force_uv:
                continue
            if new_attributes.get(key) != value:
                raise GlbTextureError(
                    f"UV projection changed attribute {key} on primitive {mesh_index}/{prim_index}"
                )

        accessor = gltf.accessors[item["accessor"]]
        if (
            accessor.componentType != 5126
            or accessor.type != "VEC2"
            or accessor.count != item["uv"].shape[0]
        ):
            raise GlbTextureError("new UV accessor has the wrong layout")
        values = _read_accessor(gltf, blob, item["accessor"])
        if not np.allclose(values, item["uv"], atol=1e-6, rtol=0.0):
            raise GlbTextureError("new UV accessor does not resolve to the projected UVs")
        if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
            raise GlbTextureError("projected UVs fall outside [0, 1]")
        if accessor.min is None or accessor.max is None:
            raise GlbTextureError("new UV accessor is missing min/max")
        if not np.allclose(accessor.min, values.min(axis=0), atol=1e-6, rtol=0.0):
            raise GlbTextureError("new UV accessor min does not match its data")
        if not np.allclose(accessor.max, values.max(axis=0), atol=1e-6, rtol=0.0):
            raise GlbTextureError("new UV accessor max does not match its data")

        view = views[accessor.bufferView]
        if int(view.get("byteOffset") or 0) % 4 != 0:
            raise GlbTextureError("new UV bufferView is not 4-byte aligned")

    return {
        "uvs_added": len(expected),
        "accessors_added": len(expected),
        "vertices": sum(item["uv"].shape[0] for item in expected),
        "triangles": sum(triangles for _, triangles, _ in before["primitives"]),
        "animations": len(gltf.animations),
        "skins": len(gltf.skins),
        "bytes_out": out_path.stat().st_size,
    }


def add_uvs(
    glb_in: str | Path,
    glb_out: str | Path,
    *,
    method: str = "box",
    padding: float = 0.01,
    force_uv: bool = False,
) -> dict:
    """Add per-vertex ``TEXCOORD_0`` to a GLB without changing its rig.

    The UVs come from :func:`spz_tex.uv_project.project_uvs`, which computes one
    coordinate pair per **existing** vertex.  The vertex buffer, index buffer,
    ``JOINTS_0``/``WEIGHTS_0``, skin, nodes and every animation are copied
    verbatim; only a new accessor, a new bufferView and the primitive's
    ``TEXCOORD_0`` reference are appended.

    Parameters
    ----------
    glb_in, glb_out:
        Paths.  ``glb_in`` is read-only; ``glb_out`` is written atomically and
        deleted again if post-write verification fails.
    method, padding:
        Forwarded to :func:`project_uvs` (``"box"``, ``"spherical"``,
        ``"cylindrical"`` or ``"planar"``).  With ``"box"`` the packed result is
        measured first; if any triangle spans cells and covers more than one
        cell of UV area (which happens when three adjacent vertices land in
        three different cells), the continuous ``"planar"`` layout is used
        instead and ``box_fallback`` is set in the result.
    force_uv:
        Overwrite an existing ``TEXCOORD_0``.  Without it, a GLB that already
        has UVs is rejected rather than silently re-projected.

    Returns
    -------
    dict
        ``{"uvs_added", "accessors_added", "vertices", "triangles",
        "animations", "skins", "bytes_in", "bytes_out", "method", "padding",
        "axis_source", "normal_edge_disagreement", "box_uv_area",
        "box_max_triangle_uv_area", "box_fallback"}`` measured on the written
        file.
    """
    src = Path(glb_in)
    dst = Path(glb_out)
    if not src.is_file():
        raise GlbTextureError(f"GLB not found: {src}")

    gltf, blob = _load_glb(src)
    original_blob = bytes(blob)
    if not gltf.buffers:
        raise GlbTextureError(f"{src} has no buffers")
    if len(gltf.buffers) != 1:
        raise GlbTextureError(
            f"{src} has {len(gltf.buffers)} buffers; only single-buffer GLBs are supported"
        )

    primitives = [
        (mesh_index, prim_index, primitive)
        for mesh_index, mesh in enumerate(gltf.meshes)
        for prim_index, primitive in enumerate(mesh.primitives)
    ]
    if not primitives:
        raise GlbTextureError(f"{src} contains no mesh primitives")

    for mesh_index, prim_index, primitive in primitives:
        attributes = primitive.attributes
        if getattr(attributes, "POSITION", None) is None:
            raise GlbTextureError(
                f"primitive {mesh_index}/{prim_index} has no POSITION attribute"
            )
        if getattr(attributes, "TEXCOORD_0", None) is not None and not force_uv:
            raise GlbTextureError(
                f"{src} already has TEXCOORD_0 on primitive {mesh_index}/"
                f"{prim_index}; pass force_uv=True to overwrite it"
            )

    before = _snapshot(gltf)
    before_views = [
        (view.byteOffset, view.byteLength, view.byteStride, view.target)
        for view in gltf.bufferViews
    ]
    before_attributes: list[dict[str, int]] = []
    expected: list[dict[str, Any]] = []
    axis_sources: list[str] = []
    disagreements: list[float] = []
    box_areas: list[float] = []
    box_triangle_areas: list[float] = []
    fallbacks: list[tuple[int, int, float]] = []

    for mesh_index, prim_index, primitive in primitives:
        attributes = primitive.attributes
        positions = _read_accessor(gltf, blob, attributes.POSITION)
        if positions.shape[1] != 3:
            raise GlbTextureError(
                f"primitive {mesh_index}/{prim_index} POSITION is not VEC3"
            )
        normal_index = getattr(attributes, "NORMAL", None)
        normals = (
            _read_accessor(gltf, blob, normal_index)
            if normal_index is not None
            else None
        )
        indices = (
            _read_accessor(gltf, blob, primitive.indices)
            if primitive.indices is not None
            else None
        )
        axis_source = "normal"
        if normals is not None:
            disagreement = _edge_disagreement(positions, normals, indices)
            if disagreement is not None:
                disagreements.append(disagreement)
                if disagreement > _NORMAL_AXIS_MAX_DISAGREEMENT:
                    # The normals are not a coherent field (the dog asset has
                    # 13% antiparallel neighbours).  Keeping them would put
                    # adjacent vertices in different cells and stretch whole
                    # triangles across the atlas.
                    normals = None
                    axis_source = "position"
        else:
            axis_source = "position"
        axis_sources.append(axis_source)

        if str(method).strip().lower() == "triplanar" and indices is not None:
            geometric = _geometric_normals(positions, indices)
            if np.any(np.linalg.norm(geometric, axis=1) > 0.0):
                normals = geometric

        try:
            uv = project_uvs(positions, normals, method=method, padding=padding)
        except ValueError as exc:
            raise GlbTextureError(
                f"cannot project primitive {mesh_index}/{prim_index}: {exc}"
            ) from exc
        if str(method).strip().lower() == "box":
            measured = _uv_triangle_area(uv, indices)
            if measured is not None:
                total_area, max_area = measured
                box_areas.append(total_area)
                box_triangle_areas.append(max_area)
                if (
                    total_area > _BOX_MAX_UV_AREA
                    or max_area > _BOX_MAX_TRIANGLE_UV_AREA
                ):
                    # Adjacent vertices in three different cells make a handful
                    # of micro-triangles span the whole atlas.  One continuous
                    # plane is the only per-vertex layout that cannot do that.
                    uv = project_uvs(
                        positions, None, method="planar", padding=padding
                    )
                    axis_source = "planar"
                    axis_sources[-1] = "planar"
                    fallbacks.append((mesh_index, prim_index, total_area))
        if uv.shape != (positions.shape[0], 2):
            raise GlbTextureError("project_uvs returned an unexpected shape")

        payload = np.ascontiguousarray(uv, dtype="<f4").tobytes()
        blob, view_index = _append_view(gltf, blob, payload, target=34962)
        accessor_index = len(gltf.accessors)
        gltf.accessors.append(
            Accessor(
                bufferView=view_index,
                componentType=5126,
                count=int(uv.shape[0]),
                type="VEC2",
                min=[float(value) for value in uv.min(axis=0)],
                max=[float(value) for value in uv.max(axis=0)],
            )
        )
        before_attributes.append(_attributes_dict(primitive))
        primitive.attributes.TEXCOORD_0 = accessor_index
        expected.append(
            {"accessor": accessor_index, "uv": uv.astype(np.float64)}
        )

    _write_glb(gltf, blob, dst)

    before_with_views = dict(before)
    before_with_views["views"] = before_views
    try:
        result = _verify_uvs(
            dst,
            before_with_views,
            before_attributes,
            expected,
            original_blob,
            force_uv,
        )
    except BaseException:
        try:
            dst.unlink()
        except OSError:
            pass
        raise
    result["bytes_in"] = src.stat().st_size
    result["method"] = str(method).strip().lower()
    result["padding"] = float(padding)
    result["axis_source"] = (
        "planar"
        if "planar" in axis_sources
        else "position"
        if axis_sources and all(source == "position" for source in axis_sources)
        else "normal"
    )
    if result["method"] != "box":
        result["axis_source"] = result["method"]
    result["normal_edge_disagreement"] = (
        max(disagreements) if disagreements else None
    )
    result["box_uv_area"] = max(box_areas) if box_areas else None
    result["box_max_triangle_uv_area"] = (
        max(box_triangle_areas) if box_triangle_areas else None
    )
    result["box_fallback"] = bool(fallbacks)
    if fallbacks:
        result["box_fallback_reason"] = (
            f"box UV area {fallbacks[0][2]:.2f} exceeds {_BOX_MAX_UV_AREA:.1f}; "
            "continuous planar layout used"
        )
    return result


def _verify_attached_texture(
    out_path: Path,
    png: bytes,
    before: dict[str, Any],
    image_index: int,
    texture_index: int,
    material: int,
) -> dict[str, int]:
    gltf = GLTF2().load(str(out_path))
    after = _snapshot(gltf)
    for key in ("nodes", "node_count", "skins", "animations", "primitives", "accessors"):
        if after[key] != before[key]:
            raise GlbTextureError(f"texture attach changed {key}")
    if len(gltf.images) != len(before["images"]) + 1:
        raise GlbTextureError("texture attach did not add exactly one image")
    if not (0 <= material < len(gltf.materials)):
        raise GlbTextureError("texture attach lost the requested material")

    pbr = gltf.materials[material].pbrMetallicRoughness
    base = None if pbr is None else pbr.baseColorTexture
    if base is None or base.index != texture_index:
        raise GlbTextureError("material does not reference the attached texture")
    if gltf.textures[texture_index].source != image_index:
        raise GlbTextureError("texture does not reference the attached image")

    document, blob = _read_glb_chunks(out_path)
    image = document["images"][image_index]
    view = document["bufferViews"][image["bufferView"]]
    start = int(view.get("byteOffset") or 0)
    if blob[start : start + int(view["byteLength"])] != png:
        raise GlbTextureError("attached image bufferView does not resolve to the PNG")
    if image.get("mimeType") != "image/png" or image.get("uri") is not None:
        raise GlbTextureError("attached image is not an embedded PNG")

    return {
        "animations": len(gltf.animations),
        "skins": len(gltf.skins),
        "material": material,
        "image_index": image_index,
        "bytes_out": out_path.stat().st_size,
    }


def attach_texture(
    glb_in: str | Path,
    png_in: str | Path,
    glb_out: str | Path,
    *,
    material: int = 0,
) -> dict:
    """Embed ``png_in`` as a new image and point ``material`` at it.

    Unlike :func:`replace_texture`, this does not require the input to already
    have an image: it appends the PNG, a texture entry (reused when one already
    references the new image) and a ``baseColorTexture`` reference, leaving the
    rig untouched.  Intended for the UV-added output of :func:`add_uvs`, which
    starts with zero images.
    """
    src = Path(glb_in)
    dst = Path(glb_out)
    if not src.is_file():
        raise GlbTextureError(f"GLB not found: {src}")
    if material < 0:
        raise GlbTextureError("material index must be >= 0")

    png = _read_png(Path(png_in))
    gltf, blob = _load_glb(src)
    if not gltf.buffers:
        raise GlbTextureError(f"{src} has no buffers")
    if len(gltf.buffers) != 1:
        raise GlbTextureError(
            f"{src} has {len(gltf.buffers)} buffers; only single-buffer GLBs are supported"
        )
    if not (0 <= material < len(gltf.materials)):
        raise GlbTextureError(
            f"{src} has {len(gltf.materials)} material(s); material {material} is out of range"
        )

    before = _snapshot(gltf)
    before["images"] = list(gltf.images)

    blob, view_index = _append_view(gltf, blob, png)

    from pygltflib import Image as GltfImage
    from pygltflib import PbrMetallicRoughness, Texture, TextureInfo

    gltf.images.append(GltfImage(bufferView=view_index, mimeType="image/png", uri=None))
    image_index = len(gltf.images) - 1

    texture_index = next(
        (i for i, texture in enumerate(gltf.textures) if texture.source == image_index),
        None,
    )
    if texture_index is None:
        gltf.textures.append(Texture(source=image_index, sampler=None))
        texture_index = len(gltf.textures) - 1

    pbr = gltf.materials[material].pbrMetallicRoughness
    if pbr is None:
        pbr = PbrMetallicRoughness()
        gltf.materials[material].pbrMetallicRoughness = pbr
    pbr.baseColorTexture = TextureInfo(index=texture_index, texCoord=0)

    _write_glb(gltf, blob, dst)

    try:
        result = _verify_attached_texture(
            dst, png, before, image_index, texture_index, material
        )
    except BaseException:
        try:
            dst.unlink()
        except OSError:
            pass
        raise
    result["bytes_in"] = src.stat().st_size
    return result
