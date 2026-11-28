"""Tests for the newer CLI feature flags and the real inpaint mask.

Every test is offline: the pipeline runs against the shared
:class:`support.FakeClient`, and payload assertions inspect the dict the real
client would POST.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from support import FakeClient, write_sphere_obj

from spz_tex import cli
from spz_tex.a1111 import A1111Error
from spz_tex.payload import build_img2img_payload
from spz_tex.style import DEFAULT_MATERIAL_SPEC
from spz_tex.types import GenerationRequest

RES = 96
ATLAS = 192


@pytest.fixture(scope="module")
def mesh_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("feature_mesh")
    return write_sphere_obj(directory / "sphere.obj", n_lat=8, n_lon=12)


def _run(mesh_path: Path, tmp_path: Path, **overrides) -> tuple[object, FakeClient, str]:
    """Run the pipeline with small, fast defaults and capture stdout."""
    client = overrides.pop("client", None) or FakeClient()
    prompt = overrides.pop("prompt", "weathered barrel")
    stream = io.StringIO()
    errors = io.StringIO()
    options = {
        "client": client,
        "views": 2,
        "res": RES,
        "atlas": ATLAS,
        "steps": 2,
        "seed": 7,
        "mode": "controlnet",
        "probe": False,
        "output": tmp_path / "out" / "sphere_textured",
        "work_dir": tmp_path / "work",
        "keep_work": True,
        "format": "glb",
        "stream": stream,
        "err_stream": errors,
    }
    options.update(overrides)
    result = cli.run_texture(mesh_path, prompt, **options)
    return result, client, stream.getvalue()


def _inpaint_requests(client: FakeClient) -> list[GenerationRequest]:
    return [r for r in client.requests if r.label.endswith("_inpaint")]


# ---------------------------------------------------------------------------
# Parser plumbing
# ---------------------------------------------------------------------------


def test_new_flag_defaults_preserve_todays_behaviour():
    args = cli.build_parser().parse_args(["m.obj", "-p", "x"])

    assert args.views == 6
    assert args.target_coverage == 0.95
    assert args.refine == 0
    assert args.refine_denoise == 0.75
    assert args.style == ""
    assert args.style_lock is True
    assert args.preview is True
    assert args.preview_gif is False
    assert args.pbr is False
    assert args.udim_files is False
    assert args.ip_adapter is False


def test_integration_flag_defaults_are_the_measured_ones():
    args = cli.build_parser().parse_args(["m.obj"])

    assert args.prompt == ""
    assert args.seam_blend is True
    assert args.seam_band == 3
    assert args.harmonize is False
    assert args.ao is False
    assert args.ao_res == 512
    assert args.ao_strength == pytest.approx(0.7)
    assert args.auto_prompt is False
    assert args.grow is False
    assert args.grow_denoise == pytest.approx(0.92)


def test_new_flags_parse_overrides():
    args = cli.build_parser().parse_args(
        [
            "m.obj",
            "-p",
            "x",
            "--views",
            "auto",
            "--target-coverage",
            "0.8",
            "--refine",
            "3",
            "--refine-denoise",
            "0.6",
            "--style",
            "wet slate",
            "--no-style-lock",
            "--no-preview",
            "--preview-gif",
            "--pbr",
            "--udim-files",
            "--ip-adapter",
            "--no-seam-blend",
            "--seam-band",
            "5",
            "--harmonize",
            "--ao",
            "--ao-res",
            "256",
            "--ao-strength",
            "0.4",
            "--auto-prompt",
            "--grow",
            "--grow-denoise",
            "0.3",
        ]
    )

    assert args.views == "auto"
    assert args.target_coverage == 0.8
    assert args.refine == 3
    assert args.refine_denoise == 0.6
    assert args.style == "wet slate"
    assert args.style_lock is False
    assert args.preview is False
    assert args.preview_gif and args.pbr and args.udim_files and args.ip_adapter
    assert args.seam_blend is False
    assert args.seam_band == 5
    assert args.harmonize and args.ao and args.auto_prompt and args.grow
    assert args.ao_res == 256
    assert args.ao_strength == pytest.approx(0.4)
    assert args.grow_denoise == pytest.approx(0.3)


def test_views_accepts_auto_and_integers_but_nothing_else():
    parser = cli.build_parser()
    assert parser.parse_args(["m.obj", "-p", "x", "--views", "auto"]).views == "auto"
    assert parser.parse_args(["m.obj", "-p", "x", "--views", "9"]).views == 9
    with pytest.raises(SystemExit):
        parser.parse_args(["m.obj", "-p", "x", "--views", "many"])


# ---------------------------------------------------------------------------
# Style lock
# ---------------------------------------------------------------------------


def test_style_lock_composes_one_prompt_for_every_view(mesh_path, tmp_path):
    result, client, stdout = _run(
        mesh_path, tmp_path, views=3, style="rusted iron oxide"
    )

    prompts = {request.prompt for request in client.requests}
    assert len(prompts) == 1
    composed = prompts.pop()
    assert "rusted iron oxide" in composed
    assert DEFAULT_MATERIAL_SPEC in composed
    assert result.effective_prompt == composed
    assert f"prompt    {composed}" in stdout

    # The negative is the shared consistency list plus the caller's negatives.
    negatives = {request.negative_prompt for request in client.requests}
    assert len(negatives) == 1
    negative = negatives.pop()
    assert "background" in negative
    assert cli.DEFAULT_NEGATIVE in negative


def test_no_style_lock_keeps_verbatim_prompts(mesh_path, tmp_path):
    prompt = "weathered barrel"
    negative = "blurry, low quality"
    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views=2,
        prompt=prompt,
        negative=negative,
        style="ignored when unlocked",
        style_lock=False,
    )

    assert client.requests
    for request in client.requests:
        assert request.prompt == prompt
        assert request.negative_prompt == negative
    assert result.effective_prompt == prompt
    # No composition happened, so the header does not echo the prompt.
    assert f"prompt    {prompt}" not in stdout


# ---------------------------------------------------------------------------
# Adaptive planning
# ---------------------------------------------------------------------------


def test_views_auto_calls_the_adaptive_planner(mesh_path, tmp_path, monkeypatch):
    calls: list[dict] = []
    real = cli.plan_views_adaptive

    def spy(mesh, **kwargs):
        calls.append(kwargs)
        return real(mesh, **kwargs)

    monkeypatch.setattr(cli, "plan_views_adaptive", spy)
    result, _client, stdout = _run(
        mesh_path,
        tmp_path,
        views="auto",
        target_coverage=0.6,
        preview=False,
    )

    assert len(calls) == 1
    assert calls[0]["target_coverage"] == pytest.approx(0.6)
    assert len(result.views) >= 2
    assert "views     auto planned" in stdout
    assert "coverage  faces" in stdout
    assert "worst az" in stdout


def test_views_auto_composes_with_refine(mesh_path, tmp_path):
    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views="auto",
        target_coverage=0.5,
        refine_passes=1,
        preview=False,
    )

    assert result.views
    assert len(_inpaint_requests(client)) == 1
    assert result.coverage >= (result.coverage_before_refine or 0.0)
    assert "refine 1/1" in stdout
    assert "pass(es)" in stdout
    assert "->" in stdout


# ---------------------------------------------------------------------------
# Refine
# ---------------------------------------------------------------------------


def test_refine_two_runs_two_inpaint_passes_and_never_loses_coverage(
    mesh_path, tmp_path
):
    result, client, stdout = _run(mesh_path, tmp_path, refine_passes=2)

    inpaints = _inpaint_requests(client)
    assert len(inpaints) == 2
    assert [request.label for request in inpaints] == [
        "refine01_inpaint",
        "refine02_inpaint",
    ]
    for request in inpaints:
        assert request.init_image is not None
        assert request.mask is not None
        assert request.denoising_strength == pytest.approx(0.75)
        payload = build_img2img_payload(request)
        assert "mask" in payload
        assert payload["inpainting_fill"] == 2

    assert len(result.refine_passes) == 2
    assert result.coverage_before_refine is not None
    assert result.coverage >= result.coverage_before_refine
    assert "refine 1/2" in stdout
    assert "refine 2/2" in stdout
    assert "->" in stdout


def test_refine_denoise_reaches_the_backend(mesh_path, tmp_path):
    _result, client, _stdout = _run(
        mesh_path, tmp_path, refine_passes=1, refine_denoise=0.55
    )
    inpaint = _inpaint_requests(client)[0]
    assert inpaint.denoising_strength == pytest.approx(0.55)


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def test_preview_is_written_by_default(mesh_path, tmp_path):
    result, _client, _stdout = _run(mesh_path, tmp_path, views=2)
    expected = tmp_path / "out" / "sphere_textured_preview.png"
    assert result.preview_path == expected
    assert expected.is_file()
    with Image.open(expected) as sheet:
        sheet.load()
        assert sheet.width > 0 and sheet.height > 0


def test_no_preview_writes_no_png(mesh_path, tmp_path):
    result, _client, _stdout = _run(mesh_path, tmp_path, views=2, preview=False)
    assert result.preview_path is None
    assert not (tmp_path / "out" / "sphere_textured_preview.png").exists()
    assert not list((tmp_path / "out").glob("*_preview.png"))


def test_preview_gif_writes_a_turntable(mesh_path, tmp_path):
    result, _client, _stdout = _run(
        mesh_path, tmp_path, views=2, preview=False, preview_gif=True
    )
    expected = tmp_path / "out" / "sphere_textured_turntable.gif"
    assert result.gif_path == expected
    assert expected.is_file()
    with Image.open(expected) as gif:
        gif.load()
        assert gif.n_frames > 1


# ---------------------------------------------------------------------------
# PBR / UDIM side-cars
# ---------------------------------------------------------------------------


def test_pbr_writes_derived_maps(mesh_path, tmp_path):
    result, _client, stdout = _run(mesh_path, tmp_path, views=2, pbr=True)
    out = tmp_path / "out"
    expected = [
        out / "sphere_textured_roughness.png",
        out / "sphere_textured_height.png",
        out / "sphere_textured_metallic.png",
    ]
    assert result.pbr_paths == expected
    for path in expected:
        assert path.is_file()
        with Image.open(path) as image:
            assert image.mode == "L"
            assert image.size == (ATLAS, ATLAS)
        assert str(path) in stdout


def test_udim_files_write_sidecars_and_manifest(mesh_path, tmp_path):
    result, _client, stdout = _run(mesh_path, tmp_path, views=2, udim_files=True)
    out = tmp_path / "out"
    tile = out / "sphere_textured.1001.png"
    manifest = out / "sphere_textured.json"

    assert result.udim_paths == [tile]
    assert tile.is_file() and manifest.is_file()
    with Image.open(tile) as image:
        assert image.size == (ATLAS, ATLAS)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    assert document["tiles"][0]["file"] == "sphere_textured.1001.png"
    assert str(tile) in stdout


# ---------------------------------------------------------------------------
# Inpaint mask payload
# ---------------------------------------------------------------------------


def _mask_image(size: int = 32) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    # Deliberately asymmetric so a swapped/mis-scaled mask is detectable.
    mask.paste(255, (size // 2, 0, size, size // 3))
    return mask


def test_img2img_payload_omits_mask_fields_without_a_mask():
    request = GenerationRequest(
        prompt="x",
        init_image=Image.new("RGB", (32, 32), (40, 50, 60)),
        denoising_strength=0.7,
    )
    payload = build_img2img_payload(request)

    for key in (
        "mask",
        "mask_blur",
        "inpainting_fill",
        "inpaint_full_res",
        "inpaint_full_res_padding",
        "inpainting_mask_invert",
    ):
        assert key not in payload


def test_img2img_payload_emits_inpaint_fields_with_a_mask():
    request = GenerationRequest(
        prompt="x",
        init_image=Image.new("RGB", (32, 32), (40, 50, 60)),
        denoising_strength=0.7,
    )
    baseline = set(build_img2img_payload(request))

    mask = _mask_image()
    request.mask = mask
    payload = build_img2img_payload(request)

    assert set(payload) - baseline == {
        "mask",
        "mask_blur",
        "inpainting_fill",
        "inpaint_full_res",
        "inpaint_full_res_padding",
        "inpainting_mask_invert",
    }
    assert payload["mask_blur"] == 4
    assert payload["inpainting_fill"] == 2
    assert payload["inpaint_full_res"] is True
    assert payload["inpaint_full_res_padding"] == 32
    assert payload["inpainting_mask_invert"] is False

    decoded = Image.open(io.BytesIO(base64.b64decode(payload["mask"])))
    decoded.load()
    assert decoded.mode == "L"
    np.testing.assert_array_equal(np.asarray(decoded), np.asarray(mask))


# ---------------------------------------------------------------------------
# IP-Adapter
# ---------------------------------------------------------------------------


def test_ip_adapter_fails_clearly_when_the_server_has_none(mesh_path, tmp_path):
    class NoIpAdapterClient(FakeClient):
        def list_ipadapter_modules(self) -> list[str]:
            return []

    with pytest.raises(A1111Error) as excinfo:
        _run(
            mesh_path,
            tmp_path,
            client=NoIpAdapterClient(),
            views=1,
            ip_adapter=True,
            preview=False,
        )

    message = str(excinfo.value)
    assert "IP-Adapter" in message
    assert "--ip-adapter" in message
    assert "omit" in message


def test_ip_adapter_fails_clearly_when_discovery_is_unavailable(
    mesh_path, tmp_path
):
    # FakeClient has no list_ipadapter_modules at all.
    with pytest.raises(A1111Error) as excinfo:
        _run(
            mesh_path,
            tmp_path,
            views=1,
            ip_adapter=True,
            preview=False,
        )
    assert "--ip-adapter" in str(excinfo.value)


def test_ip_adapter_module_is_attached_after_the_first_view(mesh_path, tmp_path):
    class WithIpAdapterClient(FakeClient):
        def list_ipadapter_modules(self) -> list[str]:
            return ["CLIP-ViT-bigG (IPAdapter)"]

    client = WithIpAdapterClient()
    result, _client, stdout = _run(
        mesh_path,
        tmp_path,
        client=client,
        views=2,
        ip_adapter=True,
        preview=False,
    )

    assert "ipadapter CLIP-ViT-bigG (IPAdapter)" in stdout
    assert client.requests[0].ip_adapter is None
    assert client.requests[1].ip_adapter is not None
    assert client.requests[1].ip_adapter["weight"] == pytest.approx(0.6)
    assert result.views


# ---------------------------------------------------------------------------
# Seam blend / AO / growth / auto-prompt (the measured defaults)
# ---------------------------------------------------------------------------


def test_run_result_exposes_baker_and_seam_stats(mesh_path, tmp_path):
    result, _client, stdout = _run(
        mesh_path, tmp_path, views=2, preview=False
    )

    assert result.baker is not None
    assert result.baker.size == ATLAS
    assert result.seam is not None
    assert result.seam.applied is True
    assert result.seam.band_px == 3
    assert "seams     " in stdout


def test_seam_blend_can_be_disabled(mesh_path, tmp_path):
    result, _client, stdout = _run(
        mesh_path, tmp_path, views=2, preview=False, seam_blend=False
    )

    assert result.seam is not None
    assert result.seam.applied is False
    assert result.seam.changed is False
    assert "seams     skipped (disabled)" in stdout


def test_single_view_reports_the_seam_skip_honestly(mesh_path, tmp_path):
    result, _client, stdout = _run(
        mesh_path, tmp_path, views=1, preview=False
    )

    assert result.seam is not None
    assert result.seam.changed is False
    assert result.seam.boundary_texels == 0
    assert "seams     skipped (single view)" in stdout


def test_ao_writes_the_map_and_darkens_the_atlas(mesh_path, tmp_path):
    plain, _client, _stdout = _run(
        mesh_path, tmp_path, views=2, preview=False,
        output=tmp_path / "plain" / "sphere",
    )
    baked, _client, stdout = _run(
        mesh_path, tmp_path, views=2, preview=False,
        output=tmp_path / "ao" / "sphere",
        ao=True, ao_res=64,
    )

    assert baked.ao is not None and baked.ao.path is not None
    assert baked.ao.path.name == "sphere_AO.png"
    assert baked.ao.path.is_file()
    assert 0.0 <= baked.ao.minimum <= baked.ao.mean <= baked.ao.maximum <= 1.0
    assert "ao        range" in stdout

    plain_pixels = np.asarray(plain.texture.convert("RGB"), dtype=np.float64)
    ao_pixels = np.asarray(baked.texture.convert("RGB"), dtype=np.float64)
    # AO may be ~1 on a convex sphere; it must never brighten the atlas.
    assert ao_pixels.mean() <= plain_pixels.mean() + 1e-9


def test_grow_replaces_the_sweep_and_reports_each_step(mesh_path, tmp_path):
    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views=3,
        preview=False,
        grow=True,
        grow_denoise=0.35,
    )

    assert result.grow_steps
    assert len(result.grow_steps) == 3 == len(result.views)
    modes = [step.mode for step in result.grow_steps]
    assert modes[0] == "seed"
    assert "grow" in modes

    assert "grow 1/3  mode=seed" in stdout
    assert any("mode=grow" in line for line in stdout.splitlines())
    assert "grow  seed 1, grow " in stdout

    # A growth request is a masked img2img; the seed is a plain txt2img.
    grow_requests = [r for r in client.requests if r.label.endswith("_grow")]
    assert grow_requests
    for request in grow_requests:
        assert request.init_image is not None
        assert request.mask is not None
        assert request.denoising_strength == pytest.approx(0.35)
    # The sweep never ran: one request per non-skip step, no more.
    assert len(client.requests) == sum(
        1 for step in result.grow_steps if step.mode != "skip"
    )


def test_auto_prompt_prints_and_uses_the_caption(mesh_path, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "suggest_prompt", lambda *a, **k: "a wooden barrel")

    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views=1,
        prompt="",
        auto_prompt=True,
        preview=False,
    )

    assert result.auto_prompt_used is True
    assert "prompt    a wooden barrel (auto)" in stdout
    assert "a wooden barrel" in client.requests[0].prompt


def test_auto_prompt_never_overrides_an_explicit_prompt(
    mesh_path, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "suggest_prompt", lambda *a, **k: "a wooden barrel")

    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views=1,
        prompt="my own material",
        auto_prompt=True,
        preview=False,
    )

    assert result.auto_prompt_used is False
    assert "(explicit; auto caption ignored)" in stdout
    assert "my own material" in client.requests[0].prompt
    assert "a wooden barrel" not in client.requests[0].prompt


def test_auto_prompt_failure_without_a_prompt_is_a_usage_error(
    mesh_path, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "suggest_prompt", lambda *a, **k: "")

    with pytest.raises(cli.UsageError, match="auto-prompt"):
        _run(
            mesh_path,
            tmp_path,
            views=1,
            prompt="",
            auto_prompt=True,
            preview=False,
        )


# ---------------------------------------------------------------------------
# Retopology
# ---------------------------------------------------------------------------


def test_retopo_flag_defaults_and_overrides():
    defaults = cli.build_parser().parse_args(["m.obj", "-p", "x"])
    assert defaults.retopo == 0
    assert defaults.retopo_samples == 400_000
    assert defaults.atlas_inpaint is False
    assert defaults.atlas_inpaint_denoise == pytest.approx(0.6)
    assert defaults.atlas_inpaint_mode == "holes"

    args = cli.build_parser().parse_args(
        [
            "m.obj",
            "-p",
            "x",
            "--retopo",
            "150",
            "--retopo-samples",
            "1234",
            "--atlas-inpaint",
            "--atlas-inpaint-denoise",
            "0.4",
            "--atlas-inpaint-mode",
            "all",
        ]
    )
    assert args.retopo == 150
    assert args.retopo_samples == 1234
    assert args.atlas_inpaint is True
    assert args.atlas_inpaint_denoise == pytest.approx(0.4)
    assert args.atlas_inpaint_mode == "all"


def test_retopo_reduces_faces_and_transfers_a_non_flat_texture(
    mesh_path, tmp_path
):
    import trimesh

    source = trimesh.load(str(mesh_path))
    source_faces = len(source.faces)

    result, _client, stdout = _run(
        mesh_path,
        tmp_path,
        views=2,
        preview=False,
        retopo=120,
        retopo_samples=20_000,
    )

    assert result.retopo is not None
    assert result.retopo.faces_before == source_faces
    assert 100 <= result.retopo.faces_after < source_faces
    assert result.retopo.strategy in {"xatlas", "box"}
    assert "retopo    " in stdout
    assert f"{source_faces:,} -> " in stdout
    assert "texture transferred in" in stdout

    # The exported asset is the low-poly mesh, not the source.
    glb = tmp_path / "out" / "sphere_textured.glb"
    assert result.outputs == [glb]
    exported = trimesh.load(str(glb), force="mesh")
    assert len(exported.faces) == result.retopo.faces_after

    # Texture transfer is real data, not a flat background fill.
    pixels = np.asarray(result.texture.convert("RGB"), dtype=np.float64)
    background = np.asarray(cli._parse_background(cli.DEFAULT_BACKGROUND))
    painted = np.any(pixels != background, axis=-1)
    assert painted.mean() > 0.1
    assert pixels[painted].std() > 5.0


def test_retopo_is_off_by_default_and_leaves_the_mesh_untouched(
    mesh_path, tmp_path
):
    import trimesh

    source = trimesh.load(str(mesh_path))
    source_faces = len(source.faces)

    result, _client, stdout = _run(mesh_path, tmp_path, views=2, preview=False)

    assert result.retopo is None
    assert "retopo    " not in stdout
    glb = tmp_path / "out" / "sphere_textured.glb"
    assert len(trimesh.load(str(glb), force="mesh").faces) == source_faces


def test_retopo_rejects_dry_run_because_there_is_nothing_to_transfer(
    mesh_path, tmp_path
):
    with pytest.raises(cli.UsageError, match="dry-run"):
        _run(
            mesh_path,
            tmp_path,
            views=1,
            retopo=120,
            dry_run=True,
            preview=False,
        )


def test_retopo_target_above_the_source_face_count_is_a_usage_error(
    mesh_path, tmp_path
):
    with pytest.raises(cli.UsageError, match="not below"):
        _run(
            mesh_path,
            tmp_path,
            views=1,
            retopo=5000,
            preview=False,
        )


# ---------------------------------------------------------------------------
# Atlas-space inpaint
# ---------------------------------------------------------------------------


def test_atlas_inpaint_holes_mode_masks_only_empty_texels(
    mesh_path, tmp_path, monkeypatch
):
    from spz_tex.atlas_inpaint import build_atlas_mask

    captured: dict[str, object] = {}
    real = cli.inpaint_atlas

    def spy(atlas, mask, client, **kwargs):
        captured["atlas"] = atlas.copy()
        captured["mask"] = np.array(mask, dtype=bool)
        captured["denoise"] = kwargs.get("denoise")
        return real(atlas, mask, client, **kwargs)

    monkeypatch.setattr(cli, "inpaint_atlas", spy)

    client = FakeClient()
    stream = io.StringIO()
    errors = io.StringIO()
    result = cli.run_texture(
        mesh_path,
        "weathered barrel",
        client=client,
        views=2,
        res=RES,
        atlas=ATLAS,
        steps=2,
        seed=7,
        mode="controlnet",
        probe=False,
        output=tmp_path / "out" / "sphere_textured",
        work_dir=tmp_path / "work",
        keep_work=True,
        format="glb",
        preview=False,
        atlas_inpaint=True,
        atlas_inpaint_denoise=0.33,
        stream=stream,
        err_stream=errors,
    )

    # The startup warning is the exact experimental caveat.
    assert cli.ATLAS_INPAINT_WARNING in errors.getvalue()
    assert "holes" in cli.ATLAS_INPAINT_WARNING
    assert result.atlas_inpaint is not None
    assert result.atlas_inpaint.masked_fraction > 0.0
    assert captured["denoise"] == pytest.approx(0.33)

    # The mask is exactly the holes-only mask: no low-confidence term and no
    # seam band, only empty but UV-covered texels (plus the context dilation
    # build_atlas_mask always applies).
    expected = build_atlas_mask(
        result.baker, low_confidence_ratio=0.0, include_seams=False
    )
    np.testing.assert_array_equal(captured["mask"], expected)
    weight = np.asarray(result.baker.weight_map(), dtype=np.float64)
    covered = np.asarray(result.baker.uv_covered_mask(), dtype=bool)
    assert (covered & (weight == 0.0)).any()

    # The exported atlas is the image the inpaint returned, and it differs
    # from the pre-inpaint atlas.
    assert not np.array_equal(
        np.asarray(captured["atlas"]), np.asarray(result.texture)
    )
    on_disk = np.asarray(Image.open(result.texture_path).convert("RGB"))
    np.testing.assert_array_equal(on_disk, np.asarray(result.texture.convert("RGB")))

    # Coverage is reported from the image, never from baker.coverage() (which
    # cannot move); it must not go down.
    assert result.texture_coverage_before_inpaint is not None
    assert result.texture_coverage_after_inpaint is not None
    assert (
        result.texture_coverage_after_inpaint
        >= result.texture_coverage_before_inpaint
    )
    # No flood of requests: only tiles that contain masked texels are sent.
    tile_requests = [
        request for request in client.requests
        if request.label.startswith("atlas_tile_")
    ]
    assert tile_requests
    for request in tile_requests:
        assert request.init_image is not None
        assert request.mask is not None
        assert request.denoising_strength == pytest.approx(0.33)


def test_retopo_and_atlas_inpaint_compose_with_preview(mesh_path, tmp_path):
    result, client, stdout = _run(
        mesh_path,
        tmp_path,
        views=2,
        retopo=120,
        retopo_samples=20_000,
        atlas_inpaint=True,
        atlas_inpaint_mode="holes",
        preview=True,
    )

    assert result.retopo is not None
    assert result.atlas_inpaint is not None
    assert result.preview_path is not None and result.preview_path.is_file()
    with Image.open(result.preview_path) as sheet:
        sheet.load()
        assert sheet.width > 0 and sheet.height > 0
    assert "inpaint   " in stdout
    assert "retopo    " in stdout
    # Preview is rendered from the final (low-poly, inpainted) atlas/mesh.
    assert any(request.label.startswith("atlas_tile_") for request in client.requests)


