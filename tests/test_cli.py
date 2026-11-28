"""Tests for the spz-tex command line: parser defaults, dry-run, error paths."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from support import ExplodingClient, FakeClient, write_no_uv_obj, write_sphere_obj

from spz_tex import cli
from spz_tex.types import GenerationRequest, GenerationResult


def _forbid_backend(*args, **kwargs):
    raise AssertionError("the CLI must not create an A1111 client here")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_parser_defaults():
    args = cli.build_parser().parse_args(["model.obj", "-p", "a rusty barrel"])

    assert args.mesh == "model.obj"
    assert args.prompt == "a rusty barrel"
    assert args.negative == cli.DEFAULT_NEGATIVE
    assert args.output is None
    assert args.format == "both"
    assert args.mode == "auto"
    assert args.denoise == 0.70
    assert args.probe is True
    assert args.require_controlnet is False
    assert args.views == 6
    assert args.res == 1024
    assert args.atlas == 2048
    assert args.steps == 28
    assert args.cfg == 7.0
    assert args.sampler == "DPM++ 2M"
    assert args.scheduler == "Karras"
    assert args.seed is None
    assert args.control_weight == 0.85
    assert args.control_guidance_end == 1.0
    assert args.controlnet_model is None
    assert args.facing_power == 2.0
    assert args.dilate == 5
    assert args.depth_contrast == 1.0
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.timeout == 900.0
    assert args.work_dir is None
    assert args.keep_work is False
    assert args.save_views is False
    assert args.dry_run is False
    assert args.background == (24, 24, 24)
    assert args.verbose is False


def test_parser_overrides():
    args = cli.build_parser().parse_args(
        [
            "m.glb",
            "--prompt",
            "mossy stone",
            "-n",
            "blurry",
            "-o",
            "out/hero",
            "--format",
            "obj",
            "--views",
            "8",
            "--res",
            "768",
            "--atlas",
            "1536",
            "--steps",
            "12",
            "--cfg",
            "6.5",
            "--sampler",
            "Euler a",
            "--scheduler",
            "normal",
            "--seed",
            "123",
            "--control-weight",
            "0.6",
            "--control-guidance-end",
            "0.8",
            "--controlnet-model",
            "depth_foo",
            "--mode",
            "controlnet",
            "--denoise",
            "0.4",
            "--no-probe",
            "--require-controlnet",
            "--facing-power",
            "1.5",
            "--dilate",
            "0",
            "--depth-contrast",
            "1.7",
            "--host",
            "0.0.0.0",
            "--port",
            "7861",
            "--timeout",
            "60",
            "--work-dir",
            "scratch",
            "--keep-work",
            "--save-views",
            "--dry-run",
            "--background",
            "#102030",
            "-v",
        ]
    )
    assert args.prompt == "mossy stone"
    assert args.negative == "blurry"
    assert args.output == "out/hero"
    assert args.format == "obj"
    assert args.views == 8 and args.res == 768 and args.atlas == 1536
    assert args.steps == 12 and args.cfg == 6.5
    assert args.sampler == "Euler a" and args.scheduler == "normal"
    assert args.seed == 123
    assert args.control_weight == 0.6 and args.control_guidance_end == 0.8
    assert args.controlnet_model == "depth_foo"
    assert args.mode == "controlnet"
    assert args.denoise == 0.4
    assert args.probe is False and args.require_controlnet is True
    assert args.facing_power == 1.5 and args.dilate == 0
    assert args.depth_contrast == 1.7
    assert (args.host, args.port, args.timeout) == ("0.0.0.0", 7861, 60.0)
    assert args.work_dir == "scratch"
    assert args.keep_work and args.save_views and args.dry_run and args.verbose
    assert args.background == (16, 32, 48)


def test_parser_rejects_bad_values():
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["m.obj", "-p", "x", "--views", "0"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["m.obj", "-p", "x", "--background", "not-a-colour"])
    # The prompt is optional now: --auto-prompt can supply it, and omitting
    # both is an exit-2 UsageError from run_texture instead of argparse.
    assert parser.parse_args(["m.obj"]).prompt == ""


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_dry_run_writes_depth_maps_without_network(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=6, n_lon=12)
    monkeypatch.setattr(cli, "A1111Client", _forbid_backend)

    work = tmp_path / "work"
    output = tmp_path / "out" / "sphere_textured"
    code = cli.main(
        [
            str(mesh),
            "-p",
            "a test sphere",
            "--dry-run",
            "--views",
            "2",
            "--res",
            "64",
            "--atlas",
            "128",
            "--work-dir",
            str(work),
            "-o",
            str(output),
        ]
    )

    assert code == 0
    depth_maps = sorted(work.glob("views/*_depth.png"))
    assert len(depth_maps) == 2
    for path in depth_maps:
        array = np.asarray(Image.open(path))
        assert array.ndim == 2 and array.dtype == np.uint8
        assert int(array.max()) > int(array.min())
    # No exports and no generation in a dry run.
    assert not output.with_suffix(".glb").exists()
    assert not output.with_suffix(".obj").exists()

    captured = capsys.readouterr()
    assert "summary" in captured.out
    assert "--dry-run" in captured.out
    assert "server" not in captured.out


def test_dry_run_never_calls_injected_client(tmp_path):
    """The reusable entry point must not touch an injected client in dry-run."""
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=6, n_lon=12)
    work = tmp_path / "work"
    result = cli.run_texture(
        mesh,
        "a test sphere",
        client=ExplodingClient(),
        dry_run=True,
        views=2,
        res=48,
        atlas=64,
        output=tmp_path / "out" / "sphere_textured",
        work_dir=work,
    )
    assert result.dry_run is True
    assert len(result.depth_paths) == 2
    assert all(path.is_file() for path in result.depth_paths)
    # Dry runs keep their depth maps even without --keep-work.
    assert result.work_dir_kept is True
    assert work.is_dir()


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_missing_uvs_exit_2_with_helpful_message(tmp_path, monkeypatch, capsys):
    mesh = write_no_uv_obj(tmp_path / "no_uvs.obj")
    monkeypatch.setattr(cli, "A1111Client", _forbid_backend)

    code = cli.main(
        [
            str(mesh),
            "-p",
            "x",
            # The front door unwraps UV-less meshes by default now; this test
            # pins the actionable failure that --unwrap never still gives.
            "--unwrap",
            "never",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 2
    stderr = capsys.readouterr().err
    assert "UV" in stderr
    assert "spz-tex" in stderr


def test_unreachable_backend_exit_3(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)

    class DeadClient:
        def ping(self) -> bool:
            return False

    monkeypatch.setattr(cli, "A1111Client", lambda *args, **kwargs: DeadClient())

    code = cli.main(
        [
            str(mesh),
            "-p",
            "x",
            "--views",
            "1",
            "--res",
            "32",
            "--atlas",
            "64",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 3
    stderr = capsys.readouterr().err
    assert "Could not connect" in stderr
    assert "--api" in stderr


def test_empty_prompt_exit_2(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)
    monkeypatch.setattr(cli, "A1111Client", _forbid_backend)

    code = cli.main(
        [
            str(mesh),
            "-p",
            "   ",
            "--dry-run",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 2
    assert "prompt" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------


def test_output_base_directory_versus_stem(tmp_path):
    assert cli._resolve_output_base(None, "barrel") == Path("out") / "barrel_textured"
    # Trailing separator => directory, even when it does not exist yet.
    assert cli._resolve_output_base("build" + os.sep, "barrel") == (
        Path("build") / "barrel_textured"
    )
    assert cli._resolve_output_base(str(tmp_path), "barrel") == (
        tmp_path / "barrel_textured"
    )
    # No suffix and no separator => a stem.
    assert cli._resolve_output_base("hero_textured", "barrel") == Path(
        "hero_textured"
    )
    # An asset extension is stripped, so "-o hero.glb" writes "hero.glb".
    assert cli._resolve_output_base("hero.glb", "barrel") == Path("hero")


def test_output_trailing_separator_writes_inside_the_directory(tmp_path):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)
    exports = tmp_path / "exports"
    result = cli.run_texture(
        mesh,
        "a test sphere",
        client=FakeClient(),
        mode="img2img",
        views=1,
        res=48,
        atlas=64,
        steps=2,
        seed=7,
        output=str(exports) + os.sep,
        work_dir=tmp_path / "work",
        keep_work=True,
        format="glb",
    )

    expected = exports / "sphere_textured.glb"
    assert result.outputs == [expected]
    assert expected.is_file()
    # The bug being guarded: never a sibling "exports.glb".
    assert not (tmp_path / "exports.glb").exists()


# ---------------------------------------------------------------------------
# Conditioning mode resolution
# ---------------------------------------------------------------------------


class _InertLiveClient:
    """Looks like a healthy server but ignores every ControlNet payload."""

    base_url = "http://test"

    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def ping(self) -> bool:
        return True

    def current_checkpoint(self) -> str:
        return "test.safetensors"

    def pick_depth_controlnet(self, preferred: str | None = None) -> str:
        return preferred or "control_v11f1p_sd15_depth"

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        return GenerationResult(
            images=[Image.new("RGB", (64, 64), (88, 88, 88))],
            seed=req.seed,
            info={},
            label=req.label,
        )


def test_require_controlnet_exits_3_when_inert(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)
    client = _InertLiveClient()
    monkeypatch.setattr(cli, "A1111Client", lambda *args, **kwargs: client)

    work = tmp_path / "work"
    code = cli.main(
        [
            str(mesh),
            "-p",
            "x",
            "--mode",
            "auto",
            "--require-controlnet",
            "--views",
            "1",
            "--res",
            "32",
            "--atlas",
            "64",
            "--work-dir",
            str(work),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 3
    stderr = capsys.readouterr().err
    assert "ignores ControlNet" in stderr
    assert "--require-controlnet" in stderr
    # Only the two probe generations ran; the run aborted before any view and
    # before the work directory was created.
    assert [request.label for request in client.requests] == ["probe", "probe"]
    assert not work.exists()


def test_require_controlnet_rejects_img2img_mode(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)
    monkeypatch.setattr(cli, "A1111Client", _forbid_backend)

    code = cli.main(
        [
            str(mesh),
            "-p",
            "x",
            "--mode",
            "img2img",
            "--require-controlnet",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 2
    assert "--require-controlnet" in capsys.readouterr().err


def test_require_controlnet_rejects_no_probe(tmp_path, monkeypatch, capsys):
    mesh = write_sphere_obj(tmp_path / "sphere.obj", n_lat=4, n_lon=8)
    monkeypatch.setattr(cli, "A1111Client", _forbid_backend)

    code = cli.main(
        [
            str(mesh),
            "-p",
            "x",
            "--require-controlnet",
            "--no-probe",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 2
    assert "--no-probe" in capsys.readouterr().err

