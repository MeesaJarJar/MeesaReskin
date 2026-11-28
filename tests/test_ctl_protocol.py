"""Offline tests for the standalone ControlNet service's payload contract.

No torch, no GPU, no HTTP: :mod:`spz_ctl.protocol` is deliberately pure stdlib,
so these tests pin the translated request and response shapes that the real
service must honour.  They complement (and do not import) the ``spz_tex`` tests.
"""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

import pytest

from spz_ctl.protocol import (
    AppliedControl,
    PayloadError,
    RequestSpec,
    build_info,
    controlnet_line,
    parse_request,
    resolve_sampler,
    resolve_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = "control_v11f1p_sd15_depth"
CONTROL_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake depth payload"


def _b64(raw: bytes = CONTROL_BYTES) -> str:
    return base64.b64encode(raw).decode("ascii")


def _control_payload(**overrides: object) -> dict:
    unit = {
        "enabled": True,
        "module": "none",
        "model": MODEL,
        "weight": 0.85,
        "image": _b64(),
        "guidance_start": 0.0,
        "guidance_end": 1.0,
    }
    unit.update(overrides)
    return {"alwayson_scripts": {"controlnet": {"args": [unit]}}}


def _txt2img(**fields: object) -> dict:
    payload: dict = {"prompt": "chipped green painted iron barrel", "steps": 12}
    payload.update(fields)
    return payload


# ---------------------------------------------------------------------------
# Payload -> RequestSpec
# ---------------------------------------------------------------------------


def test_txt2img_without_control_uses_api_defaults() -> None:
    spec = parse_request(_txt2img(), mode="txt2img")
    assert isinstance(spec, RequestSpec)
    assert spec.prompt.startswith("chipped green")
    assert spec.negative_prompt == ""
    assert spec.seed == -1
    assert spec.width == 512
    assert spec.height == 512
    assert spec.steps == 12
    assert spec.cfg_scale == 7.0
    assert spec.sampler_name == "DPM++ 2M"
    assert spec.scheduler_name == "Karras"
    assert spec.control is None
    assert spec.batch_size == 1 and spec.n_iter == 1
    assert spec.mode == "txt2img"


def test_txt2img_with_control_unit_strips_data_prefix() -> None:
    payload = _txt2img(**_control_payload(image="data:image/png;base64," + _b64()))
    spec = parse_request(payload, mode="txt2img")
    assert spec.control is not None
    assert spec.control.image_bytes == CONTROL_BYTES
    assert spec.control.model == MODEL
    assert spec.control.weight == pytest.approx(0.85)
    assert spec.control.guidance_start == 0.0
    assert spec.control.guidance_end == 1.0
    assert spec.has_control


def test_control_model_hash_suffix_is_stripped() -> None:
    spec = parse_request(
        _txt2img(**_control_payload(model=f"{MODEL} [cfd03158]")), mode="txt2img"
    )
    assert spec.control is not None
    assert spec.control.model == MODEL


def test_missing_control_unit_means_no_control() -> None:
    assert parse_request(_txt2img(), mode="txt2img").control is None
    assert (
        parse_request({"prompt": "x", "alwayson_scripts": {}}, mode="txt2img").control
        is None
    )
    # A malformed unit is ignored, not fatal: the run simply has no ControlNet.
    assert (
        parse_request(
            {"prompt": "x", "alwayson_scripts": {"controlnet": {"args": []}}},
            mode="txt2img",
        ).control
        is None
    )


@pytest.mark.parametrize("enabled", [False, "false", 0, None])
def test_disabled_unit_means_no_control(enabled: object) -> None:
    payload = _txt2img(**_control_payload(enabled=enabled))
    assert parse_request(payload, mode="txt2img").control is None


def test_control_with_null_image_means_no_control() -> None:
    payload = _txt2img(**_control_payload(image=None))
    assert parse_request(payload, mode="txt2img").control is None


def test_control_with_empty_image_means_no_control() -> None:
    payload = _txt2img(**_control_payload(image=""))
    assert parse_request(payload, mode="txt2img").control is None


def test_negative_one_seed_is_resolved_to_a_recorded_seed() -> None:
    spec = parse_request(_txt2img(seed=-1), mode="txt2img")
    assert spec.seed == -1
    resolved = resolve_seed(spec.seed)
    assert 0 <= resolved < 2**32
    assert resolved != -1
    # Explicit seeds are never randomised.
    assert resolve_seed(20261125) == 20261125
    assert resolve_seed(0) == 0
    assert parse_request(_txt2img(seed=20261125), mode="txt2img").seed == 20261125


def test_size_defaults_and_rounding() -> None:
    assert parse_request(_txt2img(), mode="txt2img").width == 512
    assert parse_request(_txt2img(width=768, height=1024), mode="txt2img").width == 768
    rounded = parse_request(_txt2img(width=1001, height=1003), mode="txt2img")
    assert rounded.width == 1000
    assert rounded.height == 1000
    # Never smaller than the ControlNet floor.
    tiny = parse_request(_txt2img(width=16, height=16), mode="txt2img")
    assert (tiny.width, tiny.height) == (64, 64)


def test_scheduler_field_beats_scheduler_name() -> None:
    spec = parse_request(
        _txt2img(sampler_name="Euler a", scheduler="Karras", scheduler_name="Euler"),
        mode="txt2img",
    )
    assert spec.scheduler_name == "Karras"

    spec = parse_request(_txt2img(scheduler_name="Normal"), mode="txt2img")
    assert spec.scheduler_name == "Normal"

    # Empty modern field falls back to the legacy name.
    spec = parse_request(
        _txt2img(scheduler="", scheduler_name="Exponential"), mode="txt2img"
    )
    assert spec.scheduler_name == "Exponential"


def test_batch_size_and_n_iter_are_clamped_to_one() -> None:
    spec = parse_request(_txt2img(batch_size=4, n_iter=3), mode="txt2img")
    assert spec.batch_size == 1
    assert spec.n_iter == 1


def test_img2img_requires_and_parses_init_image() -> None:
    payload = _txt2img(init_images=["data:image/png;base64," + _b64(b"\x89PNGinit")])
    payload["denoising_strength"] = 0.55
    spec = parse_request(payload, mode="img2img")
    assert spec.mode == "img2img"
    assert spec.init_image == b"\x89PNGinit"
    assert spec.denoising_strength == pytest.approx(0.55)
    assert spec.control is None  # no unit sent in img2img fallback mode


def test_img2img_without_init_images_is_rejected() -> None:
    with pytest.raises(PayloadError, match="init_images"):
        parse_request(_txt2img(), mode="img2img")
    with pytest.raises(PayloadError, match="init_images"):
        parse_request(_txt2img(init_images=[]), mode="img2img")


def test_mask_requires_init_images() -> None:
    mask = _b64(b"\x89PNGmask")
    with pytest.raises(PayloadError, match="init_images"):
        parse_request(_txt2img(mask=mask), mode="txt2img")
    with pytest.raises(PayloadError, match="init_images"):
        parse_request(_txt2img(mask=mask), mode="img2img")
    with pytest.raises(PayloadError, match="init_images"):
        parse_request(_txt2img(init_images=[], mask=mask), mode="img2img")


def test_mask_fields_are_parsed() -> None:
    payload = _txt2img(
        init_images=[_b64(b"\x89PNGinit")],
        mask=_b64(b"\x89PNGmask"),
        mask_blur=6,
        inpainting_mask_invert=True,
    )
    spec = parse_request(payload, mode="img2img")
    assert spec.mask == b"\x89PNGmask"
    assert spec.mask_blur == 6
    assert spec.mask_invert is True

    default = parse_request(
        _txt2img(init_images=[_b64(b"\x89PNGinit")], mask=_b64(b"\x89PNGm")),
        mode="img2img",
    )
    assert default.mask_blur == 4
    assert default.mask_invert is False

    with pytest.raises(PayloadError):
        parse_request(
            _txt2img(init_images=[_b64(b"\x89PNGinit")], mask="AAAAA"),
            mode="img2img",
        )


def test_masked_img2img_info_reports_post_composite() -> None:
    payload = _txt2img(
        init_images=[_b64(b"\x89PNGinit")],
        mask=_b64(b"\x89PNGmask"),
        denoising_strength=0.35,
    )
    masked = parse_request(payload, mode="img2img")
    info = build_info(masked, 7)
    assert (
        info["extra_generation_params"]["Inpaint area"]
        == "post-composite (approximate)"
    )

    plain = parse_request(
        _txt2img(init_images=[_b64(b"\x89PNGinit")]), mode="img2img"
    )
    assert "Inpaint area" not in build_info(plain, 7)["extra_generation_params"]


def test_invalid_base64_is_rejected() -> None:    # A base64 length of 4n+1 cannot be decoded even in lenient mode.
    with pytest.raises(PayloadError):
        parse_request(_txt2img(**_control_payload(image="A")), mode="txt2img")
    with pytest.raises(PayloadError):
        parse_request(_txt2img(**_control_payload(image="AAAAA")), mode="txt2img")


# ---------------------------------------------------------------------------
# Sampler / scheduler mapping table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sampler", "scheduler", "key", "karras"),
    [
        ("DPM++ 2M", "Karras", "DPMSolverMultistep", True),
        ("DPM++ 2M", "Normal", "DPMSolverMultistep", False),
        ("DPM++ 2M", "Automatic", "DPMSolverMultistep", False),
        ("DPM++ 2M Karras", "Automatic", "DPMSolverMultistep", True),
        ("Euler a", "Karras", "EulerAncestralDiscrete", False),
        ("Euler a", "Automatic", "EulerAncestralDiscrete", False),
        ("Euler", "Karras", "EulerDiscrete", False),
        ("Euler", "Automatic", "EulerDiscrete", False),
        ("UniPC", "Karras", "UniPC", False),
        ("UniPC", "Automatic", "UniPC", False),
        ("DDIM", "Karras", "DDIM", False),
        ("DDIM", "Automatic", "DDIM", False),
    ],
)
def test_supported_sampler_mapping(
    sampler: str, scheduler: str, key: str, karras: bool
) -> None:
    spec = resolve_sampler(sampler, scheduler)
    assert spec.key == key
    assert spec.class_name == f"{key}Scheduler"
    assert spec.use_karras_sigmas is karras
    assert spec.fallback is False


@pytest.mark.parametrize("sampler", ["DPM++ SDE", "Heun", "LMS", "", "Not A Sampler"])
def test_unknown_sampler_falls_back_to_dpmpp_2m_karras(sampler: str) -> None:
    spec = resolve_sampler(sampler, "Normal")
    assert spec.key == "DPMSolverMultistep"
    assert spec.class_name == "DPMSolverMultistepScheduler"
    assert spec.use_karras_sigmas is True
    assert spec.fallback is True


def test_unknown_scheduler_does_not_break_known_sampler() -> None:
    spec = resolve_sampler("Euler", "Some New Scheduler")
    assert (spec.key, spec.use_karras_sigmas, spec.fallback) == ("EulerDiscrete", False, False)


# ---------------------------------------------------------------------------
# Response info
# ---------------------------------------------------------------------------


def _spec_with_control() -> RequestSpec:
    payload = _txt2img(
        negative_prompt="blurry",
        width=768,
        height=512,
        cfg_scale=5.0,
        seed=20261125,
        **_control_payload(weight=0.7, guidance_end=0.9),
    )
    return parse_request(payload, mode="txt2img")


def test_info_reports_seed_size_and_truthful_controlnet_line() -> None:
    spec = _spec_with_control()
    seed = resolve_seed(spec.seed)
    applied = AppliedControl(
        model=MODEL,
        weight=spec.control.weight,
        guidance_start=spec.control.guidance_start,
        guidance_end=spec.control.guidance_end,
    )
    info = build_info(spec, seed, applied, elapsed_s=1.25)

    assert info["seed"] == 20261125 == seed
    assert info["all_seeds"] == [20261125]
    assert info["prompt"].startswith("chipped green")
    assert info["negative_prompt"] == "blurry"
    assert info["steps"] == 12
    assert info["sampler_name"] == "DPM++ 2M"
    assert info["cfg_scale"] == pytest.approx(5.0)
    assert (info["width"], info["height"]) == (768, 512)
    assert info["elapsed_s"] == pytest.approx(1.25)

    line = info["extra_generation_params"]["ControlNet 0"]
    assert line == controlnet_line(applied)
    assert "model: control_v11f1p_sd15_depth" in line
    assert "weight: 0.70" in line
    assert "ending control step: 0.90" in line
    assert "preprocessor: none (pre-rendered depth map)" in line


def test_info_omits_controlnet_line_when_nothing_was_applied() -> None:
    spec = parse_request(_txt2img(seed=7), mode="txt2img")
    info = build_info(spec, resolve_seed(spec.seed))
    assert info["seed"] == 7
    assert info["extra_generation_params"] == {}
    assert "ControlNet 0" not in info["extra_generation_params"]


def test_img2img_info_includes_denoising_strength() -> None:
    payload = _txt2img(init_images=[_b64(b"\x89PNGinit")], denoising_strength=0.6)
    spec = parse_request(payload, mode="img2img")
    info = build_info(spec, 99)
    assert info["denoising_strength"] == pytest.approx(0.6)


def test_non_object_payload_is_rejected() -> None:
    with pytest.raises(PayloadError):
        parse_request([], mode="txt2img")  # type: ignore[arg-type]
    with pytest.raises(PayloadError):
        parse_request({"prompt": "x"}, mode="not-a-mode")


def test_protocol_import_does_not_load_torch() -> None:
    """The payload layer must stay GPU-free (it is the offline test surface)."""
    code = (
        "import sys; import spz_ctl.protocol; "
        "assert 'torch' not in sys.modules, sorted(sys.modules)[:5]"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
