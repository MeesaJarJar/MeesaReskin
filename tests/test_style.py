"""Offline tests for the cross-view style lock and the IP-Adapter payload hook."""

from __future__ import annotations

import pytest
from PIL import Image

from spz_tex.payload import build_txt2img_payload, image_to_b64
from spz_tex.style import (
    DEFAULT_MATERIAL_SPEC,
    compose_prompt,
    negative_for_consistency,
    style_seed,
)
from spz_tex.types import GenerationRequest

#: Terms the consistency negative must always suppress.
_SCENERY_TERMS = (
    "background",
    "scenery",
    "horizon",
    "sky",
    "ground",
    "vignette",
    "frame",
    "border",
    "multiple objects",
)


def _reference_image() -> Image.Image:
    """Small deterministic reference image for the IP-Adapter unit."""
    return Image.new("RGB", (4, 4), (11, 22, 33))


def _request() -> GenerationRequest:
    return GenerationRequest(
        prompt="chipped green painted iron barrel with rust",
        negative_prompt="blurry",
        steps=12,
        cfg_scale=6.5,
        sampler_name="DPM++ 2M",
        scheduler_name="Karras",
        seed=1234,
        width=512,
        height=512,
        controlnet_image=_reference_image(),
        controlnet_model="control_v11f1p_sd15_depth [cfd03158]",
        controlnet_weight=0.85,
        label="az090_el+12",
    )


def _expected_single_unit_payload(req: GenerationRequest) -> dict:
    """The pre-IP-Adapter payload, spelled out as a regression contract."""
    return {
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt,
        "steps": int(req.steps),
        "cfg_scale": float(req.cfg_scale),
        "sampler_name": req.sampler_name,
        "scheduler": req.scheduler_name or "Automatic",
        "seed": int(req.seed),
        "width": int(req.width),
        "height": int(req.height),
        "batch_size": 1,
        "n_iter": 1,
        "send_images": True,
        "save_images": False,
        "do_not_save_grid": True,
        "alwayson_scripts": {
            "controlnet": {
                "args": [
                    {
                        "enabled": True,
                        "module": "None",
                        "model": req.controlnet_model,
                        "weight": float(req.controlnet_weight),
                        "image": image_to_b64(req.controlnet_image),
                        "resize_mode": 1,
                        "low_vram": False,
                        "guidance_start": float(req.controlnet_guidance_start),
                        "guidance_end": float(req.controlnet_guidance_end),
                        "pixel_perfect": True,
                        "control_mode": 0,
                        "hr_option": "Both",
                    }
                ]
            }
        },
    }


# ---------------------------------------------------------------------------
# Prompt composition
# ---------------------------------------------------------------------------


def test_compose_prompt_is_byte_identical_across_view_labels():
    variants = [
        compose_prompt("a leather bag", "worn tan leather", view_label=label)
        for label in (None, "top", "bottom", "az090_el+12", "az270_el-12")
    ]

    positives = {positive for positive, _negative in variants}
    negatives = {negative for _positive, negative in variants}
    assert positives == {"a leather bag, worn tan leather, " + DEFAULT_MATERIAL_SPEC}
    assert len(negatives) == 1

    positive, negative = variants[0]
    assert "top" not in positive
    assert "az090" not in positive
    assert "top" not in negative


def test_compose_prompt_appends_style_then_spec_in_order():
    positive, negative = compose_prompt("a barrel", "rusted iron")
    assert positive == f"a barrel, rusted iron, {DEFAULT_MATERIAL_SPEC}"
    assert positive.index("a barrel") < positive.index("rusted iron")
    assert positive.index("rusted iron") < positive.index(DEFAULT_MATERIAL_SPEC)
    assert DEFAULT_MATERIAL_SPEC in positive
    assert isinstance(negative, str) and negative


def test_compose_prompt_skips_empty_style_and_uses_custom_spec():
    positive, _negative = compose_prompt("a barrel", None, spec="flat albedo")
    assert positive == "a barrel, flat albedo"
    positive, _negative = compose_prompt("a barrel", "   ", spec="flat albedo")
    assert positive == "a barrel, flat albedo"


# ---------------------------------------------------------------------------
# Negatives
# ---------------------------------------------------------------------------


def test_negative_for_consistency_suppresses_scenery_and_preserves_extras():
    negative = negative_for_consistency("blurry, low contrast")
    for term in _SCENERY_TERMS:
        assert term in negative
    assert negative.endswith("blurry, low contrast")
    assert "horizon" in negative.split("blurry")[0]

    default = negative_for_consistency()
    assert default.split(", ")[-1] == _SCENERY_TERMS[-1]
    assert "blurry" not in default


def test_compose_prompt_negative_includes_consistency_terms():
    _positive, negative = compose_prompt("a barrel", "rusted iron")
    for term in _SCENERY_TERMS:
        assert term in negative


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def test_style_seed_defaults_to_group_seed_for_every_view():
    assert style_seed(4242, 0) == 4242
    assert style_seed(4242, 7) == 4242
    assert style_seed(-1, 3) == -1


def test_style_seed_jitter_is_stable_per_index_and_varies_across_views():
    seeds = [style_seed(4242, index, jitter=True) for index in range(6)]

    assert len(set(seeds)) == len(seeds)
    assert seeds == [style_seed(4242, index, jitter=True) for index in range(6)]
    assert all(isinstance(seed, int) and seed >= 0 for seed in seeds)
    # Same convention, different base: still deterministic.
    assert style_seed(1, 2, jitter=True) == style_seed(1, 2, jitter=True)


# ---------------------------------------------------------------------------
# Payload backward compatibility and IP-Adapter validation
# ---------------------------------------------------------------------------


def test_payload_without_ip_adapter_is_unchanged():
    req = _request()
    expected = _expected_single_unit_payload(req)

    assert build_txt2img_payload(req) == expected
    assert build_txt2img_payload(req, ip_adapter=None) == expected
    assert len(expected["alwayson_scripts"]["controlnet"]["args"]) == 1


def test_payload_appends_ip_adapter_unit_when_server_lists_module():
    req = _request()
    reference = _reference_image()
    ip_adapter = {
        "image": reference,
        "weight": 0.55,
        "model": None,
        "module": "CLIP-ViT-bigG (IPAdapter)",
        "server_modules": [
            "CLIP-ViT-H (IPAdapter)",
            "CLIP-ViT-bigG (IPAdapter)",
        ],
    }

    payload = build_txt2img_payload(req, ip_adapter=ip_adapter)
    args = payload["alwayson_scripts"]["controlnet"]["args"]

    assert len(args) == 2
    assert args[0]["module"] == "None"  # depth unit untouched
    unit = args[1]
    assert unit["enabled"] is True
    assert unit["module"] == "CLIP-ViT-bigG (IPAdapter)"
    assert unit["weight"] == pytest.approx(0.55)
    assert unit["image"] == image_to_b64(reference)
    assert "model" not in unit


def test_payload_rejects_ip_adapter_module_the_server_does_not_list():
    req = _request()
    ip_adapter = {
        "image": _reference_image(),
        "weight": 0.6,
        "module": "CLIP-ViT-bigG (IPAdapter)",
        "server_modules": ["CLIP-ViT-H (IPAdapter)"],
    }

    with pytest.raises(ValueError, match="Omit ip_adapter"):
        build_txt2img_payload(req, ip_adapter=ip_adapter)


def test_payload_rejects_ip_adapter_without_a_server_module_list():
    req = _request()
    ip_adapter = {"image": _reference_image(), "weight": 0.6}

    with pytest.raises(ValueError, match="(?i)omit ip_adapter"):
        build_txt2img_payload(req, ip_adapter=ip_adapter)
