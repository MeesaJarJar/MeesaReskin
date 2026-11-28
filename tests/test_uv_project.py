"""Offline tests for per-vertex UV projection and rig-preserving ``TEXCOORD_0``.

The fixture is the same hand-built skinned quad used by ``test_glb_texture``,
minus the UVs: positions, normals, joints, weights, one skin and one animation.
That is the smallest asset that can catch the regression this module exists to
prevent -- an unwrap that rebuilds the vertex buffer and silently re-binds the
skin weights.

Nothing here needs a GPU, a backend or the reference dog GLB.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pygltflib import (
    GLTF2,
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Attributes,
    Buffer,
    BufferView,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Skin,
)

from spz_tex.glb_texture import GlbTextureError, add_uvs, attach_texture
from spz_tex.uv_project import (
    UvProjectionError,
    project_uvs,
    project_uvs_for_mesh,
)

# ---------------------------------------------------------------------------
# UV projection
# ---------------------------------------------------------------------------

_CUBE_NORMALS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
_CUBE_VERTICES = np.array(
    [
        [1.0, 0.5, 0.5],
        [-1.0, 0.5, 0.5],
        [0.5, 1.0, 0.5],
        [0.5, -1.0, 0.5],
        [0.5, 0.5, 1.0],
        [0.5, 0.5, -1.0],
    ],
    dtype=np.float64,
)


def test_box_is_per_vertex_and_range_safe():
    rng = np.random.default_rng(0)
    vertices = rng.normal(size=(500, 3))
    normals = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    uv = project_uvs(vertices, normals)

    assert uv.shape == (500, 2)
    assert uv.dtype == np.float32
    assert uv.min() >= 0.01 and uv.max() <= 0.99
    assert np.isfinite(uv).all()


def test_every_method_is_deterministic():
    rng = np.random.default_rng(11)
    vertices = rng.normal(size=(128, 3)).astype(np.float32)
    normals = rng.normal(size=(128, 3))
    for method in ("box", "spherical", "cylindrical"):
        first = project_uvs(vertices, normals, method=method)
        second = project_uvs(vertices.copy(), normals.copy(), method=method)
        assert np.array_equal(first, second), method


def test_box_packs_six_cells_in_three_by_two_grid():
    uv = project_uvs(_CUBE_VERTICES, _CUBE_NORMALS, padding=0.0)
    cells = {
        (min(int(u * 3), 2), min(int(v * 2), 1)) for u, v in uv
    }
    assert len(cells) == 6
    # One vertex per cell, and opposite normals never share a cell.
    assert len({(round(float(u), 3), round(float(v), 3)) for u, v in uv}) == 6


def test_box_falls_back_to_position_direction_without_normals():
    rng = np.random.default_rng(3)
    vertices = rng.normal(size=(64, 3))
    with_normals = project_uvs(vertices, vertices.copy(), method="box")
    without = project_uvs(vertices, None, method="box")
    assert without.shape == with_normals.shape
    assert without.dtype == np.float32
    assert without.min() >= 0.01 and without.max() <= 0.99


def test_spherical_leaves_the_wrap_seam():
    # Longest bbox axis is Z (the pole); longitude wraps at +/-180 degrees.
    theta = np.deg2rad([-179.0, -1.0, 1.0, 179.0])
    vertices = np.stack(
        [
            np.cos(theta),
            np.sin(theta),
            np.array([-3.0, -1.0, 1.0, 3.0]),
        ],
        axis=1,
    )
    uv = project_uvs(vertices, method="spherical", padding=0.0)
    assert uv[0, 0] < 0.01 and uv[-1, 0] > 0.99
    assert np.all((uv >= 0.0) & (uv <= 1.0))
    assert uv[0, 1] < 0.5 < uv[-1, 1]


def test_triplanar_blends_without_collapsing_a_face():
    # A sphere samples all three projections; no vertex may collapse onto a
    # single line (which is what catches a pure planar map).
    theta = np.linspace(0.15, np.pi - 0.15, 18)
    phi = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    grid_theta, grid_phi = np.meshgrid(theta, phi, indexing="ij")
    vertices = np.stack(
        [
            np.sin(grid_theta) * np.cos(grid_phi),
            np.cos(grid_theta),
            np.sin(grid_theta) * np.sin(grid_phi),
        ],
        axis=-1,
    ).reshape(-1, 3)
    normals = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    uv = project_uvs(vertices, normals, method="triplanar", padding=0.0)
    assert uv.shape == (vertices.shape[0], 2)
    assert np.all((uv >= 0.0) & (uv <= 1.0))
    assert np.ptp(uv[:, 0]) > 0.6 and np.ptp(uv[:, 1]) > 0.6
    assert np.array_equal(
        uv, project_uvs(vertices, normals, method="triplanar", padding=0.0)
    )


def test_planar_is_one_continuous_frame():
    # Longest axis Z becomes u, height Y becomes v; there are no cells, so two
    # vertices that differ only along X share both coordinates (front/back
    # overlap is the documented cost).
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 1.0, 4.0],
            [0.5, 1.0, 4.0],
        ]
    )
    uv = project_uvs(vertices, method="planar", padding=0.0)
    assert np.allclose(uv[0], uv[1])
    assert np.allclose(uv[2], uv[3])
    assert np.isclose(uv[0, 0], 0.0) and np.isclose(uv[2, 0], 1.0)
    assert np.isclose(uv[0, 1], 0.0) and np.isclose(uv[2, 1], 1.0)


def test_cylindrical_height_follows_the_longest_axis():
    # Longest axis is Z; height must increase with Z.
    vertices = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 5.0],
            [-1.0, 0.0, 10.0],
        ]
    )
    uv = project_uvs(vertices, method="cylindrical", padding=0.0)
    assert uv[0, 1] < uv[1, 1] < uv[2, 1]
    assert np.all((uv >= 0.0) & (uv <= 1.0))


def test_padding_clamps_instead_of_clipping_at_zero():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    # +X projects into cell 0 (u/v start at 0); -Z into cell 5 (u/v end at 1).
    normals = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    uv = project_uvs(vertices, normals, padding=0.05)
    assert np.allclose(uv.min(axis=0), 0.05)
    assert np.allclose(uv.max(axis=0), 0.95)


@pytest.mark.parametrize("method", ["catmull", ""])
def test_unknown_method_raises(method: str):
    with pytest.raises(UvProjectionError, match="unknown projection"):
        project_uvs(_CUBE_VERTICES, method=method)


def test_method_name_is_case_and_whitespace_insensitive():
    padded = project_uvs(_CUBE_VERTICES, _CUBE_NORMALS, method="  BoX  ")
    assert np.array_equal(padded, project_uvs(_CUBE_VERTICES, _CUBE_NORMALS))


@pytest.mark.parametrize("padding", [-0.1, 0.5, 2.0, float("nan")])
def test_bad_padding_raises(padding: float):
    with pytest.raises(UvProjectionError, match="padding"):
        project_uvs(_CUBE_VERTICES, padding=padding)


def test_normals_must_match_vertex_count():
    with pytest.raises(UvProjectionError, match="normals"):
        project_uvs(_CUBE_VERTICES, _CUBE_NORMALS[:3])


def test_empty_or_malformed_vertices_raise():
    with pytest.raises(UvProjectionError, match="empty"):
        project_uvs(np.empty((0, 3)))
    with pytest.raises(UvProjectionError, match="shape"):
        project_uvs(np.zeros((4, 2)))


def test_project_uvs_for_mesh_uses_vertex_normals():
    mesh = SimpleNamespace(vertices=_CUBE_VERTICES, normals=_CUBE_NORMALS)
    uv = project_uvs_for_mesh(mesh)
    assert np.array_equal(uv, project_uvs(_CUBE_VERTICES, _CUBE_NORMALS))


# ---------------------------------------------------------------------------
# Offline skinned GLB fixture (no UVs, no images)
# ---------------------------------------------------------------------------


def _png(size: int, seed: int) -> bytes:
    array = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array, "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _skinned_glb(path: Path, *, with_uvs: bool = False) -> Path:
    positions = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    joints = np.array(
        [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]], dtype=np.uint16
    )
    weights = np.tile(np.array([0.75, 0.25, 0.0, 0.0], dtype=np.float32), (4, 1))
    times = np.array([0.0, 1.0], dtype=np.float32)
    rotations = np.array(
        [[0.0, 0.0, 0.0, 1.0], [0.0, 0.3826834, 0.0, 0.9238795]],
        dtype=np.float32,
    )

    chunks: list[bytes] = []
    views: list[BufferView] = []

    def add(data: bytes, target: int | None = None) -> int:
        offset = sum(len(chunk) + (-len(chunk) % 4) for chunk in chunks)
        chunks.append(data)
        views.append(
            BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target)
        )
        return len(views) - 1

    pos_view = add(positions.tobytes(), 34962)
    normal_view = add(normals.tobytes(), 34962)
    uv_view = add(
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32).tobytes(),
        34962,
    )
    joint_view = add(joints.tobytes(), 34962)
    weight_view = add(weights.tobytes(), 34962)
    index_view = add(indices.tobytes(), 34963)
    time_view = add(times.tobytes())
    rot_view = add(rotations.tobytes())
    blob = b"".join(chunk + b"\x00" * (-len(chunk) % 4) for chunk in chunks)

    accessors = [
        Accessor(
            bufferView=pos_view,
            componentType=5126,
            count=4,
            type="VEC3",
            min=positions.min(axis=0).tolist(),
            max=positions.max(axis=0).tolist(),
        ),
        Accessor(bufferView=normal_view, componentType=5126, count=4, type="VEC3"),
        Accessor(bufferView=joint_view, componentType=5123, count=4, type="VEC4"),
        Accessor(bufferView=weight_view, componentType=5126, count=4, type="VEC4"),
        Accessor(bufferView=index_view, componentType=5125, count=6, type="SCALAR"),
        Accessor(
            bufferView=time_view,
            componentType=5126,
            count=2,
            type="SCALAR",
            min=[0.0],
            max=[1.0],
        ),
        Accessor(bufferView=rot_view, componentType=5126, count=2, type="VEC4"),
    ]
    attributes = {
        "POSITION": 0,
        "NORMAL": 1,
        "JOINTS_0": 2,
        "WEIGHTS_0": 3,
    }
    if with_uvs:
        accessors.append(
            Accessor(bufferView=uv_view, componentType=5126, count=4, type="VEC2")
        )
        attributes["TEXCOORD_0"] = len(accessors) - 1

    mesh = Mesh(
        name="quad",
        primitives=[
            Primitive(attributes=Attributes(**attributes), indices=4, material=0)
        ],
    )
    nodes = [
        Node(name="root", children=[1]),
        Node(name="joint_a", children=[2], translation=[0.0, 0.0, 0.0]),
        Node(name="joint_b", translation=[0.0, 0.0, 0.0]),
        Node(name="quad", mesh=0, skin=0),
    ]
    animation = Animation(
        name="Spin",
        channels=[
            AnimationChannel(
                sampler=0, target=AnimationChannelTarget(node=2, path="rotation")
            )
        ],
        samplers=[AnimationSampler(input=5, output=6, interpolation="LINEAR")],
    )
    gltf = GLTF2(
        asset=Asset(version="2.0", generator="spz_tex uv tests"),
        scene=0,
        scenes=[Scene(nodes=[0, 3])],
        nodes=nodes,
        meshes=[mesh],
        skins=[Skin(name="rig", joints=[1, 2], skeleton=1)],
        animations=[animation],
        accessors=accessors,
        bufferViews=views,
        buffers=[Buffer(byteLength=len(blob))],
        materials=[
            Material(
                name="hide",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0
                ),
            )
        ],
    )
    gltf.set_binary_blob(blob)
    gltf.save(str(path))
    return path


def _json_chunk(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    json_len = struct.unpack_from("<I", raw, 12)[0]
    document = json.loads(raw[20 : 20 + json_len])
    bin_start = 20 + json_len + 8
    return document, raw[bin_start:]


def _accessor_from_document(document: dict, blob: bytes, index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    count = accessor["count"]
    components = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1}[accessor["type"]]
    dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[accessor["componentType"]]
    item = components * np.dtype(dtype).itemsize
    stride = view.get("byteStride") or item
    start = int(view.get("byteOffset") or 0) + int(accessor.get("byteOffset") or 0)
    raw = np.frombuffer(blob, dtype=np.uint8)
    rows = np.lib.stride_tricks.as_strided(
        raw[start:], shape=(count, item), strides=(stride, 1), writeable=False
    )
    return np.ascontiguousarray(rows).view(dtype).reshape(count, components)


@pytest.fixture()
def rigged_glb(tmp_path: Path) -> Path:
    return _skinned_glb(tmp_path / "rigged.glb")


@pytest.fixture()
def uv_glb(tmp_path: Path) -> Path:
    return _skinned_glb(tmp_path / "rigged_uv.glb", with_uvs=True)


# ---------------------------------------------------------------------------
# add_uvs
# ---------------------------------------------------------------------------


def test_add_uvs_adds_exactly_one_accessor_and_keeps_the_rig(
    rigged_glb: Path, tmp_path: Path
):
    out = tmp_path / "rigged_uv.glb"
    before, before_blob = _json_chunk(rigged_glb)
    result = add_uvs(rigged_glb, out)

    assert result["uvs_added"] == 1
    assert result["vertices"] == 4
    assert result["triangles"] == 2
    assert result["animations"] == 1 and result["skins"] == 1
    assert result["bytes_in"] == rigged_glb.stat().st_size

    after, blob = _json_chunk(out)
    assert len(after["accessors"]) == len(before["accessors"]) + 1
    assert len(after["bufferViews"]) == len(before["bufferViews"]) + 1
    assert after["bufferViews"][:-1] == before["bufferViews"]
    assert after["nodes"] == before["nodes"]
    assert after["skins"] == before["skins"]
    assert after["animations"] == before["animations"]
    assert after["meshes"][0]["primitives"][0]["indices"] == before["meshes"][0]["primitives"][0]["indices"]

    old_attributes = before["meshes"][0]["primitives"][0]["attributes"]
    new_attributes = after["meshes"][0]["primitives"][0]["attributes"]
    assert "TEXCOORD_0" not in old_attributes
    assert new_attributes["TEXCOORD_0"] == len(before["accessors"])
    for key, value in old_attributes.items():
        assert new_attributes[key] == value

    uv_accessor = after["accessors"][new_attributes["TEXCOORD_0"]]
    assert uv_accessor["componentType"] == 5126
    assert uv_accessor["type"] == "VEC2"
    assert uv_accessor["count"] == 4
    uv = _accessor_from_document(after, blob, new_attributes["TEXCOORD_0"])
    assert uv.shape == (4, 2)
    assert uv.min() >= 0.0 and uv.max() <= 1.0
    assert np.allclose(uv_accessor["min"], uv.min(axis=0))
    assert np.allclose(uv_accessor["max"], uv.max(axis=0))

    # The existing BIN payload is byte-identical; only the new view is appended.
    assert blob[: len(before_blob)] == before_blob
    new_view = after["bufferViews"][-1]
    assert new_view["byteOffset"] % 4 == 0
    assert new_view["target"] == 34962

    # JOINTS_0 / WEIGHTS_0 still address the same data.
    joints = _accessor_from_document(after, blob, new_attributes["JOINTS_0"])
    weights = _accessor_from_document(after, blob, new_attributes["WEIGHTS_0"])
    assert joints.shape == (4, 4) and float(weights.sum()) == pytest.approx(4.0)


def test_add_uvs_is_byte_deterministic(rigged_glb: Path, tmp_path: Path):
    first = tmp_path / "first.glb"
    second = tmp_path / "second.glb"
    add_uvs(rigged_glb, first)
    add_uvs(rigged_glb, second)
    assert first.read_bytes() == second.read_bytes()


def test_add_uvs_accepts_each_method(rigged_glb: Path, tmp_path: Path):
    for method in ("box", "spherical", "cylindrical"):
        out = tmp_path / f"{method}.glb"
        result = add_uvs(rigged_glb, out, method=method, padding=0.02)
        assert result["uvs_added"] == 1
        assert result["method"] == method
        assert result["padding"] == pytest.approx(0.02)


def test_add_uvs_rejects_an_existing_texcoord(uv_glb: Path, tmp_path: Path):
    out = tmp_path / "out.glb"
    with pytest.raises(GlbTextureError, match="already has TEXCOORD_0"):
        add_uvs(uv_glb, out)
    assert not out.exists()


def test_add_uvs_force_uv_repoints_the_attribute(uv_glb: Path, tmp_path: Path):
    out = tmp_path / "forced.glb"
    before, _ = _json_chunk(uv_glb)
    result = add_uvs(uv_glb, out, force_uv=True)
    after, _ = _json_chunk(out)
    assert result["uvs_added"] == 1
    assert len(after["accessors"]) == len(before["accessors"]) + 1
    assert (
        after["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
        == len(before["accessors"])
    )
    assert after["skins"] == before["skins"]


def test_add_uvs_rejects_missing_glb(tmp_path: Path):
    with pytest.raises(GlbTextureError, match="not found"):
        add_uvs(tmp_path / "nope.glb", tmp_path / "out.glb")


# ---------------------------------------------------------------------------
# attach_texture
# ---------------------------------------------------------------------------


def test_attach_texture_adds_image_and_keeps_the_rig(rigged_glb: Path, tmp_path: Path):
    png_path = tmp_path / "fur.png"
    png_path.write_bytes(_png(32, 5))
    out = tmp_path / "textured.glb"
    before, _ = _json_chunk(rigged_glb)

    result = attach_texture(rigged_glb, png_path, out, material=0)

    assert result["animations"] == 1 and result["skins"] == 1
    assert result["material"] == 0
    after, blob = _json_chunk(out)
    assert len(after["images"]) == 1
    assert after["images"][0]["mimeType"] == "image/png"
    assert "uri" not in after["images"][0]
    texture = after["textures"][after["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    assert texture["source"] == 0

    image_view = after["bufferViews"][after["images"][0]["bufferView"]]
    start = int(image_view.get("byteOffset") or 0)
    assert blob[start : start + int(image_view["byteLength"])] == png_path.read_bytes()

    for key in ("nodes", "skins", "animations", "meshes"):
        assert after[key] == before[key], key
    assert after["accessors"] == before["accessors"]


def test_attach_texture_rejects_bad_material(rigged_glb: Path, tmp_path: Path):
    png_path = tmp_path / "fur.png"
    png_path.write_bytes(_png(16, 6))
    with pytest.raises(GlbTextureError, match="out of range"):
        attach_texture(rigged_glb, png_path, tmp_path / "out.glb", material=4)
