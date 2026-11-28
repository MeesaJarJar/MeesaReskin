"""Offline end-to-end tests for the spz_tex pipeline.

Everything here runs against a synthetic sphere and a fake A1111 client, so the
suite never needs a Stable Diffusion server or a network connection.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass

import numpy as np
import pytest
import trimesh
from PIL import Image
from support import (
    BACKGROUND,
    FakeClient,
    count_background,
    write_sphere_obj,
)

from spz_tex import probe as probe_module
from spz_tex.cli import RunResult, run_texture
from spz_tex.geometry import build_uv_layout, load_mesh
from spz_tex.payload import build_img2img_payload, build_txt2img_payload

#: Resolution used by the pipeline tests; small enough to stay fast, big enough
#: that the atlas has real detail.
RES = 192
ATLAS = 512
SEED = 4242


@dataclass
class Bundle:
    result: RunResult
    client: FakeClient


def _first_mesh(loaded: object) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        return next(iter(loaded.geometry.values()))
    assert isinstance(loaded, trimesh.Trimesh)
    return loaded


def _material_image(mesh: trimesh.Trimesh) -> Image.Image | None:
    material = getattr(mesh.visual, "material", None)
    for attribute in ("image", "baseColorTexture"):
        image = getattr(material, attribute, None)
        if isinstance(image, Image.Image):
            return image
    return None


def _read_glb(path) -> tuple[dict, bytes | None]:
    """Parse a GLB container into (glTF JSON, binary chunk) with no extra deps.

    GLB layout: a 12-byte header (magic, version, total length) followed by
    length-prefixed chunks; the first chunk is the UTF-8 JSON document, the
    optional second one is the BIN buffer holding embedded images.
    """
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a GLB file"  # b"glTF"
    assert version == 2
    assert total == len(data)

    document: dict | None = None
    binary: bytes | None = None
    offset = 12
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:  # b"JSON"
            document = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942:  # b"BIN\0"
            binary = body
        offset += 8 + length
    assert document is not None, "GLB has no JSON chunk"
    return document, binary


@pytest.fixture(scope="module")
def mesh_path(tmp_path_factory: pytest.TempPathFactory):
    directory = tmp_path_factory.mktemp("mesh")
    return write_sphere_obj(directory / "sphere.obj")


@pytest.fixture(scope="module")
def three_views(mesh_path, tmp_path_factory):
    directory = tmp_path_factory.mktemp("three_views")
    client = FakeClient()
    result = run_texture(
        mesh_path,
        "test sphere texture",
        client=client,
        views=3,
        res=RES,
        atlas=ATLAS,
        steps=4,
        cfg=5.0,
        seed=SEED,
        # These tests exercise the bake and export stages; pin the ControlNet
        # path so the auto probe cannot change what the fake is asked for.
        mode="controlnet",
        probe=False,
        output=directory / "sphere_textured",
        work_dir=directory / "work",
        keep_work=True,
        format="both",
    )
    return Bundle(result=result, client=client)


# ---------------------------------------------------------------------------
# Preflight / layout
# ---------------------------------------------------------------------------


def test_layout_is_a_single_tile(mesh_path):
    mesh = load_mesh(mesh_path)
    layout = build_uv_layout(mesh)
    assert layout.tile_count == 1
    assert layout.grid == (1, 1)
    assert not layout.udim
    # UVs survive the load as strictly per-vertex data.
    assert mesh.uvs.shape == (mesh.vertex_count, 2)


def test_run_metadata(three_views):
    result = three_views.result
    assert result.seed == SEED
    assert result.dry_run is False
    assert result.tile_count == 1
    assert len(result.views) == 3
    assert [view.index for view in result.views] == [1, 2, 3]
    assert result.outputs, "pipeline produced no exports"


# ---------------------------------------------------------------------------
# GLB export
# ---------------------------------------------------------------------------


def test_glb_embeds_texture_and_is_deterministic(three_views, mesh_path):
    result = three_views.result
    glb = next(path for path in result.outputs if path.suffix == ".glb")
    assert glb.is_file()

    reloaded = _first_mesh(trimesh.load(str(glb)))
    assert reloaded.visual is not None
    assert reloaded.visual.uv is not None
    assert reloaded.visual.uv.shape[0] == reloaded.vertices.shape[0]
    embedded = _material_image(reloaded)
    assert embedded is not None and embedded.size == (ATLAS, ATLAS)

    # ``load_mesh`` normalises to a unit sphere; the export must undo that and
    # reproduce the input file's bounds exactly (within float32/OBJ precision).
    source = _first_mesh(trimesh.load(str(mesh_path), force="mesh", process=True))
    np.testing.assert_allclose(reloaded.bounds, source.bounds, atol=1e-4)


def test_glb_material_is_matte_dielectric(three_views):
    """The GLB must carry an explicit matte PBR material, not glTF defaults.

    glTF defaults ``metallicFactor`` to 1.0, which renders every textured
    surface as chrome.  The export writes the dielectric values explicitly.
    """
    result = three_views.result
    glb = next(path for path in result.outputs if path.suffix == ".glb")
    document, binary = _read_glb(glb)

    assert len(document["materials"]) == 1
    pbr = document["materials"][0]["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == 0.0
    assert 0.5 <= pbr["roughnessFactor"] <= 0.95
    assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]
    assert "baseColorTexture" in pbr

    # The base colour image must be embedded in the BIN chunk, as PNG.
    images = document["images"]
    assert images, "GLB has no embedded images"
    assert images[0]["mimeType"] == "image/png"
    assert binary is not None
    view = document["bufferViews"][images[0]["bufferView"]]
    start = view.get("byteOffset", 0)
    blob = binary[start: start + view["byteLength"]]
    assert blob.startswith(b"\x89PNG\r\n\x1a\n")


# ---------------------------------------------------------------------------
# OBJ export
# ---------------------------------------------------------------------------


def test_obj_mtl_and_png_written(three_views, mesh_path):
    result = three_views.result
    obj = next(path for path in result.outputs if path.suffix == ".obj")
    mtl = obj.with_suffix(".mtl")
    png = obj.with_suffix(".png")
    assert obj.is_file() and mtl.is_file() and png.is_file()

    mtl_text = mtl.read_text(encoding="utf-8")
    assert "map_Kd" in mtl_text and png.name in mtl_text

    texture = Image.open(png)
    assert texture.size == (ATLAS, ATLAS)
    assert texture.mode == "RGB"

    with obj.open("r", encoding="utf-8") as handle:
        obj_text = handle.read()
    assert "mtllib" in obj_text and "usemtl" in obj_text and "\nvt " in obj_text

    source = _first_mesh(trimesh.load(str(mesh_path), force="mesh", process=True))
    exported = _first_mesh(trimesh.load(str(obj), force="mesh", process=True))
    np.testing.assert_allclose(exported.bounds, source.bounds, atol=1e-4)


# ---------------------------------------------------------------------------
# Baked texture content
# ---------------------------------------------------------------------------


def test_texture_is_not_flat(three_views):
    result = three_views.result
    assert result.texture is not None
    array = np.asarray(result.texture.convert("RGB")).astype(np.float64)
    assert array.shape == (ATLAS, ATLAS, 3)

    is_background = np.all(array == np.asarray(BACKGROUND), axis=-1)
    written = array[~is_background]
    assert written.shape[0] > array.shape[0] * array.shape[1] * 0.1
    assert written.std() > 5.0, "baked atlas is (nearly) a single flat colour"


def test_coverage_grows_with_views(three_views):
    coverages = [view.coverage for view in three_views.result.views]
    assert 0.0 < coverages[0] < 1.0
    assert coverages[-1] > coverages[0]
    assert three_views.result.coverage == pytest.approx(coverages[-1])
    # A closed sphere seen from one side leaves the far side empty, so three
    # views must end up above the single-view figure.
    assert coverages[-1] > 0.35

    # Same seed for every view: style coherence needs one seed, resolved once.
    seeds = {request.seed for request in three_views.client.requests}
    assert seeds == {SEED}
    labels = [request.label for request in three_views.client.requests]
    assert labels == [view.label for view in three_views.result.views]


def test_multiview_bake_is_deterministic(three_views, mesh_path, tmp_path_factory):
    directory = tmp_path_factory.mktemp("repeat")
    repeat = run_texture(
        mesh_path,
        "test sphere texture",
        client=FakeClient(),
        views=3,
        res=RES,
        atlas=ATLAS,
        steps=4,
        cfg=5.0,
        seed=SEED,
        mode="controlnet",
        probe=False,
        output=directory / "sphere_textured",
        work_dir=directory / "work",
        keep_work=True,
        format="glb",
    )
    assert np.array_equal(
        np.asarray(three_views.result.texture), np.asarray(repeat.texture)
    )
    assert repeat.coverage == pytest.approx(three_views.result.coverage)


# ---------------------------------------------------------------------------
# Seam dilation
# ---------------------------------------------------------------------------


def test_dilation_reduces_background_texels(three_views, mesh_path, tmp_path_factory):
    directory = tmp_path_factory.mktemp("undilated")
    work = directory / "work"
    plain = run_texture(
        mesh_path,
        "test sphere texture",
        client=FakeClient(),
        views=3,
        res=RES,
        atlas=ATLAS,
        steps=4,
        cfg=5.0,
        seed=SEED,
        mode="controlnet",
        probe=False,
        output=directory / "sphere_textured",
        work_dir=work,
        dilate=0,
        format="glb",
    )
    assert plain.texture is not None
    background_plain = count_background(plain.texture)
    background_dilated = count_background(three_views.result.texture)
    assert background_plain > background_dilated
    # Without --keep-work the intermediates are cleaned up on success.
    assert not work.exists()


# ---------------------------------------------------------------------------
# Conditioning modes
# ---------------------------------------------------------------------------


def test_img2img_mode_sends_normals_init_without_controlnet(
    mesh_path, tmp_path_factory
):
    """img2img mode must drop the ControlNet unit and seed from the normals."""
    directory = tmp_path_factory.mktemp("img2img")
    client = FakeClient()
    result = run_texture(
        mesh_path,
        "test sphere texture",
        client=client,
        mode="img2img",
        denoise=0.55,
        views=2,
        res=RES,
        atlas=ATLAS,
        steps=4,
        cfg=5.0,
        seed=SEED,
        output=directory / "sphere_textured",
        work_dir=directory / "work",
        keep_work=True,
        format="both",
    )

    assert result.mode == "img2img"
    assert result.probe is None
    assert result.denoise == pytest.approx(0.55)
    suffixes = {path.suffix for path in result.outputs}
    assert suffixes == {".glb", ".obj"}
    assert all(path.is_file() for path in result.outputs)
    assert result.texture is not None

    assert len(client.requests) == 2
    for request in client.requests:
        assert request.controlnet_image is None
        assert request.controlnet_model is None
        assert request.init_image is not None
        assert request.init_image.size == (RES, RES)
        assert request.denoising_strength == pytest.approx(0.55)

        # The payload the real client would POST must carry neither an
        # alwayson_scripts block nor any ControlNet key at all.
        payload = build_img2img_payload(request)
        assert "alwayson_scripts" not in payload
        assert "controlnet" not in payload
        assert payload["denoising_strength"] == pytest.approx(0.55)
        assert len(payload["init_images"]) == 1


def test_auto_falls_back_to_img2img_when_controlnet_is_inert(
    mesh_path, tmp_path_factory
):
    """The offline fake ignores conditioning, so auto must resolve to img2img."""
    probe_module.clear_cache()
    directory = tmp_path_factory.mktemp("auto_inert")
    client = FakeClient()
    stream, errors = io.StringIO(), io.StringIO()
    result = run_texture(
        mesh_path,
        "test sphere texture",
        client=client,
        views=1,
        res=64,
        atlas=128,
        steps=2,
        cfg=5.0,
        seed=SEED,
        mode="auto",
        output=directory / "sphere_textured",
        work_dir=directory / "work",
        keep_work=True,
        format="glb",
        stream=stream,
        err_stream=errors,
    )

    assert result.mode == "img2img"
    assert result.probe is not None
    assert result.probe.active is False
    assert result.outputs and result.outputs[0].is_file()

    stdout = stream.getvalue()
    stderr = errors.getvalue()
    assert "mode      img2img" in stdout
    assert "ControlNet inert" in stdout
    assert "warning: the server accepts but ignores ControlNet" in stderr
    assert "Install/enable a working sd-webui-controlnet" in stderr
    assert "no effect" in result.probe.reason

    # Two probe generations, then one labelled view; the probe must not leak
    # into the per-view timings.
    labels = [request.label for request in client.requests]
    assert labels.count("probe") == 2
    assert [view.label for view in result.views] == [
        label for label in labels if label != "probe"
    ]
    view_requests = [r for r in client.requests if r.label != "probe"]
    assert all(request.controlnet_image is None for request in view_requests)
    assert all(request.init_image is not None for request in view_requests)


# ---------------------------------------------------------------------------
# ControlNet wire contract
# ---------------------------------------------------------------------------


def test_controlnet_unit_emits_registered_module_and_raw_model_name(three_views):
    """The alwayson unit must use the registered "None" and keep ``[hash]``.

    Both details fail silently on Forge: lower-case ``"none"`` is not a
    preprocessor registry key (``bound_check_params`` then raises on ``None``),
    and a model name stripped of ``[hash]`` misses the extension's
    ``controlnet_filename_dict`` (``KeyError``).  Either way Forge swallows the
    exception and samples with no conditioning at all while returning HTTP 200.
    """
    request = next(
        request
        for request in three_views.client.requests
        if request.controlnet_image is not None
    )
    # The fake server supplied this spelling; the pipeline must not rewrite it.
    assert request.controlnet_model == FakeClient.CONTROLNET_MODEL

    payload = build_txt2img_payload(request)
    unit = payload["alwayson_scripts"]["controlnet"]["args"][0]
    assert unit["module"] == "None"
    assert unit["model"] == "control_v11f1p_sd15_depth [cfd03158]"

