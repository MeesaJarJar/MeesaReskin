"""Offline tests for :mod:`spz_tex.glb_texture`.

The fixture is a hand-built, tiny *skinned* GLB: a two-triangle quad driven by
two joints with one animation clip and an embedded 8x8 PNG.  It is small
enough to commit to memory, but it exercises every structure the real pig GLB
relies on (JOINTS_0/WEIGHTS_0, skin, joint nodes, animation channels, one
material referencing one image), so a regression that drops the rig fails here
without a 6 MB asset.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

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
    Texture,
    TextureInfo,
)
from pygltflib import (
    Image as GltfImage,
)
from support import REPO_ROOT, optional_asset_path

from spz_tex.glb_texture import GlbTextureError, replace_texture

#: The rigged pig is a 6 MB third-party asset and is not redistributed.  Look
#: for it where a run leaves it (``out/``), where a contributor may drop it
#: (``test_meshes/`` or ``SPZ_TEST_MESHES``); the test skips when none exists so
#: a clean clone still passes.  Because the resolved path is fixed at import,
#: a run that creates ``out/pig_rigged.glb`` must be a separate pytest process.
PIG = optional_asset_path("pig_rigged.glb") or (REPO_ROOT / "out" / "pig_rigged.glb")


def _png(size: int, seed: int) -> bytes:
    array = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array, "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _skinned_glb(path: Path) -> Path:
    """Write a 4-vertex skinned GLB with one animation and one image."""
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
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    joints = np.array(
        [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]], dtype=np.uint16
    )
    weights = np.tile(np.array([0.75, 0.25, 0.0, 0.0], dtype=np.float32), (4, 1))
    times = np.array([0.0, 1.0], dtype=np.float32)
    rotations = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.3826834, 0.0, 0.9238795],
        ],
        dtype=np.float32,
    )
    image_bytes = _png(8, 1)

    chunks: list[bytes] = []

    def add(data: bytes, target: int | None = None) -> int:
        offset = sum(len(c) + (-len(c) % 4) for c in chunks)
        chunks.append(data)
        views.append(BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target))
        return len(views) - 1

    views: list[BufferView] = []
    pos_view = add(positions.tobytes(), 34962)
    normal_view = add(normals.tobytes(), 34962)
    uv_view = add(uvs.tobytes(), 34962)
    joint_view = add(joints.tobytes(), 34962)
    weight_view = add(weights.tobytes(), 34962)
    index_view = add(indices.tobytes(), 34963)
    time_view = add(times.tobytes())
    rot_view = add(rotations.tobytes())
    image_view = add(image_bytes)

    blob = b"".join(c + b"\x00" * (-len(c) % 4) for c in chunks)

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
        Accessor(bufferView=uv_view, componentType=5126, count=4, type="VEC2"),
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

    mesh = Mesh(
        name="quad",
        primitives=[
            Primitive(
                attributes=Attributes(
                    POSITION=0,
                    NORMAL=1,
                    TEXCOORD_0=2,
                    JOINTS_0=3,
                    WEIGHTS_0=4,
                ),
                indices=5,
                material=0,
            )
        ],
    )
    nodes = [
        Node(name="root", children=[1]),
        Node(name="joint_a", children=[2], translation=[0.0, 0.0, 0.0]),
        Node(name="joint_b", translation=[0.0, 0.0, 0.0]),
        Node(name="quad", mesh=0, skin=0),
    ]
    skin = Skin(name="rig", joints=[1, 2], skeleton=1, inverseBindMatrices=None)
    animation = Animation(
        name="Spin",
        channels=[
            AnimationChannel(
                sampler=0, target=AnimationChannelTarget(node=2, path="rotation")
            )
        ],
        samplers=[AnimationSampler(input=6, output=7, interpolation="LINEAR")],
    )

    gltf = GLTF2(
        asset=Asset(version="2.0", generator="spz_tex tests"),
        scene=0,
        scenes=[Scene(nodes=[0, 3])],
        nodes=nodes,
        meshes=[mesh],
        skins=[skin],
        animations=[animation],
        accessors=accessors,
        bufferViews=views,
        buffers=[Buffer(byteLength=len(blob))],
        images=[GltfImage(bufferView=image_view, mimeType="image/png")],
        textures=[Texture(source=0, sampler=None)],
        materials=[
            Material(
                name="hide",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorTexture=TextureInfo(index=0, texCoord=0)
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


def _extract_image(path: Path, index: int = 0) -> bytes:
    document, blob = _json_chunk(path)
    view = document["bufferViews"][document["images"][index]["bufferView"]]
    start = int(view.get("byteOffset") or 0)
    return blob[start : start + int(view["byteLength"])]


@pytest.fixture()
def skinned_glb(tmp_path: Path) -> Path:
    return _skinned_glb(tmp_path / "rigged.glb")


@pytest.fixture()
def replacement_png(tmp_path: Path) -> Path:
    path = tmp_path / "hide.png"
    path.write_bytes(_png(64, 7))
    return path


def test_replaces_png_and_preserves_rig(
    skinned_glb: Path, replacement_png: Path, tmp_path: Path
):
    out = tmp_path / "rigged_new.glb"
    png = replacement_png.read_bytes()
    before_json, _ = _json_chunk(skinned_glb)
    before_size = skinned_glb.stat().st_size

    result = replace_texture(skinned_glb, replacement_png, out)

    assert result == {
        "animations": 1,
        "skins": 1,
        "bytes_in": before_size,
        "bytes_out": out.stat().st_size,
    }
    assert out.stat().st_size > before_size  # the 8x8 fixture PNG was replaced by a 64x64 one
    assert _extract_image(out) == png

    after_json, _ = _json_chunk(out)
    for key in ("nodes", "meshes", "skins", "animations", "accessors", "materials", "textures"):
        assert after_json[key] == before_json[key], key
    assert after_json["images"][0]["mimeType"] == "image/png"
    assert "uri" not in after_json["images"][0] or after_json["images"][0]["uri"] is None

    # Existing bufferViews must keep their offsets; the new one is appended.
    assert len(after_json["bufferViews"]) == len(before_json["bufferViews"]) + 1
    assert after_json["bufferViews"][:-1] == before_json["bufferViews"]
    new_view = after_json["bufferViews"][-1]
    assert new_view["byteOffset"] % 4 == 0


def test_idempotent_on_its_own_output(
    skinned_glb: Path, replacement_png: Path, tmp_path: Path
):
    first = tmp_path / "first.glb"
    second = tmp_path / "second.glb"
    png = replacement_png.read_bytes()

    replace_texture(skinned_glb, replacement_png, first)
    result = replace_texture(first, replacement_png, second)

    assert result["animations"] == 1 and result["skins"] == 1
    assert _extract_image(second) == png
    assert _extract_image(first) == _extract_image(second)
    a, _ = _json_chunk(first)
    b, _ = _json_chunk(second)
    assert a["animations"] == b["animations"]
    assert a["skins"] == b["skins"]
    assert a["meshes"] == b["meshes"]


def test_material_argument_keeps_assignment(
    skinned_glb: Path, replacement_png: Path, tmp_path: Path
):
    out = tmp_path / "material.glb"
    replace_texture(skinned_glb, replacement_png, out, material=0)
    document, _ = _json_chunk(out)
    texture_index = document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    assert document["textures"][texture_index]["source"] == 0


def test_rejects_non_png(skinned_glb: Path, tmp_path: Path):
    fake = tmp_path / "hide.jpg"
    fake.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64)
    with pytest.raises(GlbTextureError, match="not a PNG"):
        replace_texture(skinned_glb, fake, tmp_path / "out.glb")
    assert not (tmp_path / "out.glb").exists()


def test_rejects_index_out_of_range(skinned_glb: Path, replacement_png: Path, tmp_path: Path):
    with pytest.raises(GlbTextureError, match="out of range"):
        replace_texture(skinned_glb, replacement_png, tmp_path / "out.glb", image_index=3)


def test_rejects_glb_without_images(replacement_png: Path, tmp_path: Path):
    source = _skinned_glb(tmp_path / "rigged.glb")
    gltf = GLTF2().load(str(source))
    gltf.images = []
    gltf.textures = []
    gltf.materials[0].pbrMetallicRoughness.baseColorTexture = None
    empty = tmp_path / "no_image.glb"
    gltf.save(str(empty))

    with pytest.raises(GlbTextureError, match="no images"):
        replace_texture(empty, replacement_png, tmp_path / "out.glb")


def test_rejects_missing_glb(replacement_png: Path, tmp_path: Path):
    with pytest.raises(GlbTextureError, match="not found"):
        replace_texture(tmp_path / "nope.glb", replacement_png, tmp_path / "out.glb")


@pytest.mark.skipif(not PIG.is_file(), reason="real pig GLB not checked out")
def test_real_pig_glb_preserves_every_clip(replacement_png: Path, tmp_path: Path):
    out = tmp_path / "pig_retested.glb"
    result = replace_texture(PIG, replacement_png, out)

    assert result["animations"] == 7
    assert result["skins"] == 1
    assert _extract_image(out) == replacement_png.read_bytes()

    document, _ = _json_chunk(out)
    names = [animation["name"] for animation in document["animations"]]
    assert names == ["Idle", "Walk", "Run", "Fidget", "Attack1", "Gethit", "Die1"]
    assert len(document["skins"]) == 1
    prim = document["meshes"][0]["primitives"][0]
    assert document["accessors"][prim["attributes"]["POSITION"]]["count"] == 49732
    assert document["accessors"][prim["indices"]]["count"] // 3 == 79990
