"""Regression tests for the two defects fixed on 2026-11-25.

1. Authored hard-edge normals must survive ``load_mesh``.
2. Generated diffusion backdrop must never be baked as texture.

The UV/atlas round-trip guard lives here too: it reads the exported GLB's own
``TEXCOORD_0`` and samples the atlas image at those coordinates, which is the
check that would have caught an image-space V flip in ``map_uv_image``.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np
from PIL import Image
from support import write_obj, write_sphere_obj

from spz_tex.artmask import art_subject_mask
from spz_tex.camera import build_view
from spz_tex.geometry import build_uv_layout, export_glb, load_mesh
from spz_tex.project import UvBaker
from spz_tex.renderer import NORMALS_BACKGROUND, render_view

# ---------------------------------------------------------------------------
# GLB reading helpers (standard library only, no trimesh)
# ---------------------------------------------------------------------------


def _read_glb(path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and total == len(data)
    document: dict | None = None
    binary: bytes | None = None
    offset = 12
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        body = data[offset + 8 : offset + 8 + length]
        if kind == 0x4E4F534A:  # JSON
            document = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942:  # BIN
            binary = body
        offset += 8 + length
    assert document is not None and binary is not None
    return document, binary


_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}
_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}


def _accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_DTYPES[accessor["componentType"]])
    width = _COMPONENTS[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    array = np.ndarray(
        (accessor["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=start,
        strides=(stride, dtype.itemsize),
    )
    return np.array(array)


def _embedded_image(document: dict, binary: bytes) -> Image.Image:
    image = document["images"][0]
    view = document["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    blob = binary[start : start + view["byteLength"]]
    return Image.open(io.BytesIO(blob)).convert("RGB")


# ---------------------------------------------------------------------------
# 1. UV <-> atlas round trip
# ---------------------------------------------------------------------------


def _four_quad_mesh(path):
    """Four quads, each UV-mapped inside one atlas quadrant."""
    vertices = []
    uvs = []
    faces = []
    quad_uv = {
        0: (0.05, 0.45, 0.05, 0.45),  # bottom-left
        1: (0.55, 0.95, 0.05, 0.45),  # bottom-right
        2: (0.05, 0.45, 0.55, 0.95),  # top-left
        3: (0.55, 0.95, 0.55, 0.95),  # top-right
    }
    for quad, (u0, u1, v0, v1) in quad_uv.items():
        base = len(vertices)
        x = quad * 2.0
        vertices.extend(
            [
                (x, 0.0, 0.0),
                (x + 1.0, 0.0, 0.0),
                (x + 1.0, 1.0, 0.0),
                (x, 1.0, 0.0),
            ]
        )
        uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    return write_obj(
        path,
        np.asarray(vertices),
        np.asarray(faces),
        np.asarray(uvs),
    )


def _marker_atlas(size: int = 64) -> Image.Image:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    image[:half, :half] = (255, 0, 0)      # top-left   red
    image[:half, half:] = (0, 255, 0)      # top-right  green
    image[half:, :half] = (0, 0, 255)      # bottom-left blue
    image[half:, half:] = (255, 255, 0)    # bottom-right yellow
    return Image.fromarray(image, "RGB")


def test_glb_texcoords_sample_the_baked_atlas_in_both_axes(tmp_path):
    """A marker atlas + the GLB's own TEXCOORD_0 must agree on both axes.

    glTF texture coordinates put ``(0, 0)`` at the image's **top-left**, while
    the bake writes the atlas through ``map_uv_image`` (``v`` already flipped).
    The exporter therefore writes ``TEXCOORD_0 = (u, 1 - v)``; sampling the
    embedded atlas with the glTF row convention must reproduce the marker.
    Sentinels: a face in the model's top-right quadrant samples green, a U flip
    gives red, a V flip yellow and a 180 rotation blue, so a single-axis
    disagreement fails.
    """
    mesh_path = _four_quad_mesh(tmp_path / "quads.obj")
    mesh = load_mesh(mesh_path, normalize=False)
    layout = build_uv_layout(mesh)
    glb = export_glb(mesh, _marker_atlas(), layout, tmp_path / "quads.glb")

    document, binary = _read_glb(glb)
    primitive = document["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    assert "TEXCOORD_0" in attributes

    texcoords = _accessor(document, binary, attributes["TEXCOORD_0"])
    indices = _accessor(document, binary, primitive["indices"]).reshape(-1, 3)
    assert texcoords.shape == (mesh.vertex_count, 2)

    # The exported UVs must be exactly the bake-side image UVs: same U, and
    # the V flip map_uv_image applies (which is also glTF's top-left origin).
    image_uv, _ = layout.map_uv_image(mesh.uvs)
    np.testing.assert_allclose(texcoords[:, 0], image_uv[:, 0], atol=1e-6)
    np.testing.assert_allclose(texcoords[:, 1], image_uv[:, 1], atol=1e-6)
    np.testing.assert_allclose(texcoords[:, 0], mesh.uvs[:, 0], atol=1e-6)
    np.testing.assert_allclose(texcoords[:, 1], 1.0 - mesh.uvs[:, 1], atol=1e-6)

    atlas = np.asarray(_embedded_image(document, binary))
    height, width = atlas.shape[:2]

    expected = {
        (False, False): (255, 0, 0),      # top-left     red
        (False, True): (0, 255, 0),       # top-right    green
        (True, False): (0, 0, 255),       # bottom-left  blue
        (True, True): (255, 255, 0),      # bottom-right yellow
    }
    seen = set()
    for face in indices:
        uv = texcoords[face].mean(axis=0)  # glTF UV: row 0 at the image top
        col = int(np.clip(uv[0] * width, 0, width - 1))
        row = int(np.clip(uv[1] * height, 0, height - 1))
        quadrant = (bool(uv[1] > 0.5), bool(uv[0] > 0.5))
        want = expected[quadrant]
        got = tuple(int(channel) for channel in atlas[row, col])
        assert got == want, (
            f"face uv={uv} sampled atlas[{row},{col}]={got}, expected {want}"
        )
        seen.add(quadrant)
    assert seen == set(expected), "the marker atlas did not cover all quadrants"


# ---------------------------------------------------------------------------
# 2. Hard edges preserved
# ---------------------------------------------------------------------------


def _write_authored_cube(path):
    """A cube whose OBJ gives every face corner its own normal and UV."""
    positions = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    quads = [
        ((0, 3, 2, 1), (0, 0, -1)),  # -Z
        ((4, 5, 6, 7), (0, 0, 1)),   # +Z
        ((0, 1, 5, 4), (0, -1, 0)),  # -Y
        ((3, 7, 6, 2), (0, 1, 0)),   # +Y
        ((0, 4, 7, 3), (-1, 0, 0)),  # -X
        ((1, 2, 6, 5), (1, 0, 0)),   # +X
    ]
    lines = ["# authored hard-edge cube"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in positions)
    # One distinct vt/vn record per face corner: 6 faces * 4 corners.
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for _ in quads:
        lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in uv_quad)
    for _quad, normal in quads:
        nx, ny, nz = normal
        for _corner in range(4):
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
    for face_index, (corners, _normal) in enumerate(quads):
        base_t = face_index * 4
        base_n = face_index * 4
        a, b, c, d = corners
        lines.append(
            "f "
            f"{a + 1}/{base_t + 1}/{base_n + 1} "
            f"{b + 1}/{base_t + 2}/{base_n + 2} "
            f"{c + 1}/{base_t + 3}/{base_n + 3} "
            f"{d + 1}/{base_t + 4}/{base_n + 4}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def test_authored_face_normals_keep_24_vertex_records(tmp_path):
    """A cube with authored normals must stay 24 corners, not weld to 8.

    The cube has six distinct *directions* (its faces); the authored data has
    24 normal records.  Keeping 24 vertices proves the loader un-welds on
    ``(position, uv, normal)`` instead of averaging the corners into eight
    smooth normals.
    """
    mesh = load_mesh(_write_authored_cube(tmp_path / "cube.obj"), normalize=False)
    assert mesh.vertex_count == 24
    assert mesh.normals.shape == (24, 3)
    # Six face directions, not eight smooth corner averages.
    unique = np.unique(np.round(mesh.normals, 5), axis=0)
    assert unique.shape[0] == 6
    assert {tuple(np.round(row, 5)) for row in unique} == {
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    }

    # Every corner normal is its own face's normal, i.e. hard edges survived.
    tri = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces)]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    for corner in range(3):
        dots = np.einsum(
            "ij,ij->i",
            face_normals,
            np.asarray(mesh.normals)[np.asarray(mesh.faces)[:, corner]],
        )
        assert np.all(dots > 0.999)


def test_smooth_sphere_ends_up_with_one_normal_per_position(tmp_path):
    """The crease fallback must not invent splits inside a smooth region."""
    mesh = load_mesh(
        write_sphere_obj(tmp_path / "sphere.obj", n_lat=12, n_lon=24),
        normalize=False,
    )
    positions = np.round(np.asarray(mesh.vertices), 5)
    normals = np.round(np.asarray(mesh.normals), 4)
    unique_positions = np.unique(positions, axis=0)
    combined = np.unique(np.concatenate([positions, normals], axis=1), axis=0)
    # One normal per distinct position (UV-seam duplicates share it).
    assert combined.shape[0] == unique_positions.shape[0]
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-4)


def test_art_mask_is_on_by_default_and_can_be_disabled():
    from spz_tex.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["m.obj", "-p", "x"]).art_mask is True
    assert parser.parse_args(["m.obj", "-p", "x", "--no-art-mask"]).art_mask is False


# ---------------------------------------------------------------------------
# 3. Art mask
# ---------------------------------------------------------------------------


def test_art_mask_rejects_backdrop_and_drifted_backdrop():
    backdrop = Image.new("RGB", (16, 16), NORMALS_BACKGROUND)
    assert not art_subject_mask(backdrop).any()

    drifted = Image.new("RGB", (16, 16), (104, 104, 145))
    assert not art_subject_mask(drifted).any()

    subject = Image.new("RGB", (16, 16), (210, 40, 30))
    assert art_subject_mask(subject).all()

    half = np.zeros((16, 16, 3), dtype=np.uint8)
    half[:, :8] = (210, 40, 30)
    half[:, 8:] = NORMALS_BACKGROUND
    mask = art_subject_mask(half)
    assert mask[:, :7].all()
    assert not mask[:, 8:].any()


def _flat_plane(path):
    vertices = np.asarray(
        [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], dtype=np.float64
    )
    uvs = np.asarray([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float64)
    faces = np.asarray([(0, 1, 2), (0, 2, 3)], dtype=np.int64)
    return write_obj(path, vertices, faces, uvs)


def _split_art(size: int = 64) -> Image.Image:
    array = np.empty((size, size, 3), dtype=np.uint8)
    array[:, : size // 2] = (205, 35, 30)          # subject
    array[:, size // 2 :] = NORMALS_BACKGROUND      # backdrop
    return Image.fromarray(array, "RGB")


def _lavender(array: np.ndarray) -> np.ndarray:
    """The same test the shipped-art diagnosis used."""
    rgb = array.astype(np.int32)
    return (rgb[..., 2] > rgb[..., 0] + 25) & (rgb[..., 2] > 110)


def _bake_plane(tmp_path, masked: bool, name: str, dilate: int = 0):
    mesh = load_mesh(_flat_plane(tmp_path / f"{name}.obj"), normalize=False)
    layout = build_uv_layout(mesh)
    view = build_view(
        eye=(0.0, 0.0, 3.0),
        target=(0.0, 0.0, 0.0),
        fov_y_deg=40.0,
        near=0.1,
        far=10.0,
        width=64,
        height=64,
    )
    render = render_view(mesh, view)
    art = _split_art()
    baker = UvBaker(mesh, layout, size=64)
    mask = art_subject_mask(art) if masked else None
    baker.add(view, render, art, 2.0, art_mask=mask)
    atlas = np.asarray(
        baker.result(background=(24, 24, 24), dilate_px=dilate)
    )
    return baker, atlas


def test_bake_with_art_mask_does_not_write_backdrop(tmp_path):
    baker, atlas = _bake_plane(tmp_path, masked=True, name="masked")

    # The mask rejected roughly the backdrop half of the lit plane.
    assert baker.lit_samples > 0
    assert 0.3 < baker.rejected_backdrop / baker.lit_samples < 0.7

    written = np.any(atlas != 24, axis=2)
    assert written.sum() > 0.2 * atlas.shape[0] * atlas.shape[1]
    # No lavender anywhere: nothing sampled the backpack half.
    assert not _lavender(atlas).any()
    # The subject half did land.
    subject = (
        (atlas[..., 0] > 150) & (atlas[..., 1] < 90) & (atlas[..., 2] < 90)
    )
    assert subject.sum() > 0.2 * atlas.shape[0] * atlas.shape[1]


def test_bake_without_art_mask_writes_backdrop(tmp_path):
    baker, atlas = _bake_plane(tmp_path, masked=False, name="unmasked")

    assert baker.lit_samples == 0 and baker.rejected_backdrop == 0
    # Proof that the mask, not the baker, removed the lavender.
    lavender = _lavender(atlas)
    assert lavender.sum() > 0.2 * atlas.shape[0] * atlas.shape[1]


def test_masked_bake_fills_the_holes_it_would_leave(tmp_path):
    """With dilation on, rejected backdrop must not leave black UV holes.

    The plane's UV island covers the whole atlas, so after the fill there is
    almost no background left and still no lavender: the masked region takes
    its colour from the surrounding written texels.
    """
    _, atlas = _bake_plane(tmp_path, masked=True, name="masked_filled", dilate=5)

    background = np.all(atlas == 24, axis=2)
    assert background.mean() < 0.05
    assert not _lavender(atlas).any()
