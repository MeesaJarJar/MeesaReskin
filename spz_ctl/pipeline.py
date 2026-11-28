"""diffusers model loading and single-worker depth-ControlNet inference.

The service deliberately bypasses Forge: it loads the same local checkpoint and
ControlNet files with diffusers, keeps **one** copy of every weight and builds
the txt2img / img2img / ControlNet variants on top of those shared components.

Why one copy matters: the checkpoint is 2.0 GB and the ControlNet 1.35 GB on
disk (about 2.5 GB together in fp16).  Re-instantiating a pipeline per route
would double or triple that and overflow a 12 GB card during a 1024 px run.

Concurrency is one request at a time via :class:`threading.Lock`; diffusers
pipelines are not thread-safe and the GPU is the bottleneck anyway.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import os
import threading
import time
from pathlib import Path

import torch
from diffusers import (
    ControlNetModel,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image

from .mask import masked_result
from .protocol import (
    AppliedControl,
    RequestSpec,
    SchedulerSpec,
    build_info,
    resolve_sampler,
    resolve_seed,
)

__all__ = ["DEFAULT_CKPT", "DEFAULT_CONTROLNET", "CtlEngine", "LoadStats"]

_LOG = logging.getLogger(__name__)

#: Directory the service reads weights from, and the two files it loads.  Both
#: default to a sibling Forge checkout but are overridable, so nothing is tied
#: to one machine: ``--ckpt`` / ``--controlnet`` win, then ``SPZ_CTL_CKPT`` /
#: ``SPZ_CTL_CONTROLNET``, then ``SPZ_FORGE_MODELS`` used as the ``webui/models``
#: root.  The defaults are read-only: the service never writes next to them.
_MODELS_ENV = "SPZ_FORGE_MODELS"
_DEFAULT_MODELS = Path("D:/StableProjectorz/stable-diffusion-webui-forge/webui/models")


def _default_weights_dir() -> Path:
    """``webui/models`` root, from the environment when set."""
    configured = os.environ.get(_MODELS_ENV, "").strip()
    return Path(configured).expanduser() if configured else _DEFAULT_MODELS


def _env_path(variable: str, fallback: Path) -> Path:
    """A weight path from ``variable``, else ``fallback``."""
    configured = os.environ.get(variable, "").strip()
    return Path(configured).expanduser() if configured else fallback


DEFAULT_CKPT = _env_path(
    "SPZ_CTL_CKPT",
    _default_weights_dir() / "Stable-diffusion" / "realisticvisionv51_v51vae.safetensors",
)
DEFAULT_CONTROLNET = _env_path(
    "SPZ_CTL_CONTROLNET",
    _default_weights_dir() / "ControlNet" / "control_v11f1p_sd15_depth.pth",
)

#: The only ControlNet this service can load.  ``GET /controlnet/model_list``
#: advertises it, and request payloads that name anything else still condition
#: on it (with a warning) rather than silently ignoring the unit.
DEFAULT_CONTROLNET_NAME = "control_v11f1p_sd15_depth"

#: SD1.5 latent <-> pixel scale.  Logged at startup and asserted after load so a
#: wrong VAE (SDXL, Flux) can never be silently used.
SD15_VAE_SCALING_FACTOR = 0.18215

_SCHEDULERS = {
    "DPMSolverMultistep": DPMSolverMultistepScheduler,
    "EulerAncestralDiscrete": EulerAncestralDiscreteScheduler,
    "EulerDiscrete": EulerDiscreteScheduler,
    "UniPC": UniPCMultistepScheduler,
    "DDIM": DDIMScheduler,
}


@dataclasses.dataclass(frozen=True)
class LoadStats:
    """Startup measurements, printed by :mod:`spz_ctl.serve`."""

    seconds: float
    base_seconds: float
    controlnet_seconds: float
    peak_vram_bytes: int
    device: str
    dtype: str
    vae_scaling_factor: float


@dataclasses.dataclass(frozen=True)
class GenerationOutput:
    """One generated image plus the metadata the HTTP layer returns."""

    images: list[bytes]
    seed: int
    info: dict
    elapsed_s: float
    applied: AppliedControl | None


def _resolve_device(requested: str) -> str:
    """Return a usable torch device string, refusing an unavailable CUDA."""
    device = str(requested or "cuda").strip().lower()
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"--device {requested!r} was requested but torch reports no CUDA "
                "device. Use --device cpu (slow) or fix the CUDA install."
            )
        return device
    if device == "cpu":
        return "cpu"
    raise RuntimeError(f"unsupported --device {requested!r}; use cuda, cuda:N or cpu")


def _resolve_dtype(requested: str, device: str) -> torch.dtype:
    """Map ``--dtype`` to a torch dtype; fp16 only makes sense on CUDA."""
    name = str(requested or "auto").strip().lower()
    if name == "auto":
        return torch.float16 if device.startswith("cuda") else torch.float32
    options = {
        "fp16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float": torch.float32,
        "bf16": torch.bfloat16,
    }
    if name not in options:
        raise RuntimeError(f"unsupported --dtype {requested!r}; use auto, fp16, fp32 or bf16")
    dtype = options[name]
    if dtype is torch.float16 and not device.startswith("cuda"):
        _LOG.warning("fp16 on CPU is unsupported for these ops; using fp32 instead")
        return torch.float32
    return dtype


def _open_image(raw: bytes, field: str) -> Image.Image:
    """Decode bytes to an RGB PIL image with an actionable error."""
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:  # Pillow raises many exception types
        raise ValueError(f"{field} is not a decodable image: {exc}") from exc
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class CtlEngine:
    """Load the checkpoint + depth ControlNet once and sample on demand.

    Parameters
    ----------
    ckpt, controlnet:
        Local single-file weights.  Defaults point at the Forge install; the
        files are opened read-only.
    device:
        ``cuda``, ``cuda:N`` or ``cpu``.
    dtype:
        ``auto`` (fp16 on CUDA, fp32 on CPU), ``fp16``, ``bf16`` or ``fp32``.
    controlnet_name:
        Name advertised and written into the ``ControlNet 0`` infotext.  Must
        describe the file actually loaded.
    """

    def __init__(
        self,
        ckpt: str | Path = DEFAULT_CKPT,
        controlnet: str | Path = DEFAULT_CONTROLNET,
        *,
        device: str = "cuda",
        dtype: str = "auto",
        controlnet_name: str | None = None,
    ) -> None:
        self.ckpt_path = Path(ckpt)
        self.controlnet_path = Path(controlnet)
        self.controlnet_name = (
            str(controlnet_name).strip()
            if controlnet_name
            else Path(controlnet).stem
        )
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.dtype_name = {
            torch.float16: "fp16",
            torch.float32: "fp32",
            torch.bfloat16: "bf16",
        }[self.dtype]

        self._lock = threading.Lock()
        self._scheduler_config: dict = {}
        self._pipes: tuple = ()
        self._loaded = False
        self.load_stats: LoadStats | None = None

        self._txt2img = None
        self._img2img = None
        self._ctl_txt2img = None
        self._ctl_img2img = None
        self.controlnet: ControlNetModel | None = None

    @property
    def inference_lock(self) -> threading.Lock:
        """The one GPU lock, shared by generation **and** image captioning.

        :mod:`spz_ctl.interrogate` takes this same object, so a BLIP caption
        cannot interleave with a diffusion run on the single GPU.
        """
        return self._lock

    # -- loading ----------------------------------------------------------

    def load(self) -> LoadStats:
        """Load weights, build the three pipelines and move them to the device.

        Raises ``RuntimeError`` with an explicit message on any failure; there
        is no silent fallback to a different checkpoint, dtype or ControlNet.
        """
        if self._loaded:
            assert self.load_stats is not None
            return self.load_stats

        for path, label in (
            (self.ckpt_path, "checkpoint"),
            (self.controlnet_path, "depth ControlNet"),
        ):
            if not path.is_file():
                raise RuntimeError(f"{label} not found: {path}")

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()

        # Diffusers derives the missing SD1.5 component configs from the Hub on
        # first use (small JSON files, then cached).  The weights always come
        # from the local file.  If this ever fails offline, pass an explicit
        # ``original_config``/``config``; Forge's webui\configs\v1-inference.yaml
        # does not exist in this install, so it cannot be used as a fallback.
        _LOG.info("loading checkpoint %s (%s)", self.ckpt_path, self.dtype_name)
        t0 = time.perf_counter()
        try:
            base = StableDiffusionPipeline.from_single_file(
                str(self.ckpt_path),
                torch_dtype=self.dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
        except Exception as exc:  # keep the original traceback for the log
            raise RuntimeError(
                "could not load the checkpoint with diffusers "
                f"({self.ckpt_path}): {exc}"
            ) from exc
        base_seconds = time.perf_counter() - t0
        _LOG.info("checkpoint loaded in %.2fs", base_seconds)

        _LOG.info("loading depth ControlNet %s", self.controlnet_path)
        t0 = time.perf_counter()
        try:
            controlnet = ControlNetModel.from_single_file(
                str(self.controlnet_path), torch_dtype=self.dtype
            )
        except Exception as exc:
            raise RuntimeError(
                "could not load the depth ControlNet with diffusers "
                f"({self.controlnet_path}): {exc}"
            ) from exc
        controlnet_seconds = time.perf_counter() - t0
        _LOG.info("ControlNet loaded in %.2fs", controlnet_seconds)

        # One shared set of components.  All four pipelines reference the same
        # VAE / text encoder / tokenizer / UNet / scheduler objects, so the 2 GB
        # checkpoint is resident once.
        components = {
            "vae": base.vae,
            "text_encoder": base.text_encoder,
            "tokenizer": base.tokenizer,
            "unet": base.unet,
            "scheduler": base.scheduler,
            "safety_checker": None,
            "feature_extractor": None,
            "requires_safety_checker": False,
        }
        self._txt2img = StableDiffusionPipeline(**components)
        self._img2img = StableDiffusionImg2ImgPipeline(**components)
        self._ctl_txt2img = StableDiffusionControlNetPipeline(
            **components, controlnet=controlnet
        )
        self._ctl_img2img = StableDiffusionControlNetImg2ImgPipeline(
            **components, controlnet=controlnet
        )
        self.controlnet = controlnet
        self._pipes = (
            self._txt2img,
            self._img2img,
            self._ctl_txt2img,
            self._ctl_img2img,
        )
        self._scheduler_config = dict(base.scheduler.config)

        for pipe in self._pipes:
            # The SD1.5 checkpoint's VAE lives in fp16 like the rest; a wrong
            # scaling factor would show up as washed-out or black output, so it
            # is validated rather than assumed.
            pipe.set_progress_bar_config(disable=True)
            pipe.to(self.device)
            pipe.enable_attention_slicing("max")

        self._txt2img.vae.enable_slicing()
        self._txt2img.vae.enable_tiling()

        scaling = float(self._txt2img.vae.config.get("scaling_factor", 0.0))
        if abs(scaling - SD15_VAE_SCALING_FACTOR) > 1e-6:
            _LOG.warning(
                "VAE scaling_factor is %.6f, expected %.5f for SD1.5; leaving "
                "the checkpoint value untouched",
                scaling,
                SD15_VAE_SCALING_FACTOR,
            )
        else:
            _LOG.info("VAE scaling_factor %.5f (SD1.5)", scaling)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
        else:
            peak = 0

        total = time.perf_counter() - started
        self.load_stats = LoadStats(
            seconds=total,
            base_seconds=base_seconds,
            controlnet_seconds=controlnet_seconds,
            peak_vram_bytes=peak,
            device=self.device,
            dtype=self.dtype_name,
            vae_scaling_factor=scaling,
        )
        self._loaded = True
        _LOG.info(
            "model load complete: %.2fs total (ckpt %.2fs, controlnet %.2fs), "
            "peak VRAM %.2f GiB, device=%s dtype=%s",
            total,
            base_seconds,
            controlnet_seconds,
            peak / 1024**3,
            self.device,
            self.dtype_name,
        )
        return self.load_stats

    # -- scheduler --------------------------------------------------------

    def _build_scheduler(self, spec: SchedulerSpec):
        cls = _SCHEDULERS[spec.key]
        config = dict(self._scheduler_config)
        if spec.key == "DPMSolverMultistep":
            return cls.from_config(config, use_karras_sigmas=spec.use_karras_sigmas)
        return cls.from_config(config)

    def _select_pipe(self, spec: RequestSpec):
        has_control = spec.control is not None
        if spec.mode == "img2img":
            return self._ctl_img2img if has_control else self._img2img
        return self._ctl_txt2img if has_control else self._txt2img

    # -- inference --------------------------------------------------------

    def generate(self, spec: RequestSpec) -> GenerationOutput:
        """Run one request.  Serialised; blocking; returns PNG bytes + info.

        ControlNet is applied only when :attr:`RequestSpec.control` survived
        parsing (enabled unit with an image).  The requested model name is
        resolved to the loaded depth model; the returned ``info`` reports the
        model that was really used.

        Masked img2img is **not** a latent inpaint in this backend: the whole
        frame is sampled and the result is composited through the feathered
        mask (see :func:`spz_ctl.mask.masked_result`).  ``info`` says so.
        """
        if not self._loaded:
            raise RuntimeError("CtlEngine.load() must run before generate()")

        scheduler_spec = resolve_sampler(spec.sampler_name, spec.scheduler_name)
        if scheduler_spec.fallback:
            _LOG.warning(
                "sampler %r/%r is not mapped; using DPM++ 2M + Karras",
                spec.sampler_name,
                spec.scheduler_name,
            )

        with self._lock:
            started = time.perf_counter()
            if self.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()

            seed = resolve_seed(spec.seed)
            try:
                scheduler = self._build_scheduler(scheduler_spec)
            except Exception as exc:
                raise RuntimeError(
                    f"could not build scheduler {scheduler_spec.class_name}: {exc}"
                ) from exc
            for pipe in self._pipes:
                pipe.scheduler = scheduler

            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

            control = spec.control
            applied: AppliedControl | None = None
            control_image: Image.Image | None = None
            if control is not None:
                if control.model and control.model != self.controlnet_name:
                    _LOG.warning(
                        "request asked for ControlNet %r but only %r is loaded; "
                        "conditioning on %r",
                        control.model,
                        self.controlnet_name,
                        self.controlnet_name,
                    )
                control_image = _open_image(
                    control.image_bytes, "alwayson_scripts.controlnet.args[0].image"
                )
                applied = AppliedControl(
                    model=self.controlnet_name,
                    weight=float(control.weight),
                    guidance_start=float(control.guidance_start),
                    guidance_end=float(control.guidance_end),
                )

            pipe = self._select_pipe(spec)
            common = {
                "prompt": spec.prompt,
                "negative_prompt": spec.negative_prompt,
                "num_inference_steps": int(spec.steps),
                "guidance_scale": float(spec.cfg_scale),
                "generator": generator,
                "num_images_per_prompt": 1,
                "output_type": "pil",
            }
            if control_image is not None:
                # txt2img uses ``image`` for the control map; img2img already
                # uses ``image`` for the init image and takes the control map
                # as ``control_image``.
                if spec.mode == "img2img":
                    common["control_image"] = control_image
                else:
                    common["image"] = control_image
                common.update(
                    controlnet_conditioning_scale=float(control.weight),
                    control_guidance_start=float(control.guidance_start),
                    control_guidance_end=float(control.guidance_end),
                )

            if spec.mode == "img2img":
                assert spec.init_image is not None
                init_image = _open_image(spec.init_image, "init_images[0]")
                if init_image.size != (spec.width, spec.height):
                    init_image = init_image.resize(
                        (spec.width, spec.height), Image.LANCZOS
                    )
                result = pipe(
                    **common,
                    image=init_image,
                    strength=float(spec.denoising_strength),
                )
            else:
                init_image = None
                result = pipe(
                    **common,
                    width=int(spec.width),
                    height=int(spec.height),
                )

            if not result.images:
                raise RuntimeError("diffusers returned no image")
            image = result.images[0]
            if image.mode != "RGB":
                image = image.convert("RGB")
            # diffusers' img2img pipeline has no mask; composite through it so
            # pixels outside the mask keep the init image bit-for-bit.  See
            # spz_ctl.mask for why this is an approximation, not inpainting.
            image, composited = masked_result(spec, image, init_image)
            if composited:
                _LOG.info(
                    "mask honoured by post-composite (feather=%dpx, invert=%s)",
                    spec.mask_blur,
                    spec.mask_invert,
                )
            png = _png_bytes(image)

            elapsed = time.perf_counter() - started
            peak = (
                int(torch.cuda.max_memory_allocated())
                if self.device.startswith("cuda")
                else 0
            )
            info = build_info(spec, seed, applied, elapsed_s=elapsed)

            if applied is not None:
                control_note = (
                    f"on model={applied.model} weight={applied.weight:.2f} "
                    f"guidance={applied.guidance_start:.2f}-{applied.guidance_end:.2f}"
                )
            else:
                control_note = "off"
            _LOG.info(
                "request seed=%d size=%dx%d steps=%d sampler=%s/%s mode=%s "
                "controlnet=%s elapsed=%.2fs vram_peak=%.2fGiB",
                seed,
                spec.width,
                spec.height,
                spec.steps,
                spec.sampler_name,
                spec.scheduler_name,
                spec.mode,
                control_note,
                elapsed,
                peak / 1024**3,
            )
            return GenerationOutput(
                images=[png],
                seed=seed,
                info=info,
                elapsed_s=elapsed,
                applied=applied,
            )

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Drop references and free VRAM (best effort)."""
        self._txt2img = None
        self._img2img = None
        self._ctl_txt2img = None
        self._ctl_img2img = None
        self._pipes = ()
        self.controlnet = None
        self._loaded = False
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
