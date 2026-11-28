# `spz_ctl` — standalone depth-ControlNet service

`spz_ctl` is a small FastAPI/diffusers server that applies a depth ControlNet
for `spz_tex` without going through Forge's WebUI.  It speaks the narrow A1111
API subset that [`spz_tex.a1111.A1111Client`](spz_tex/a1111.py) already uses, so
the CLI needs only `--port 7861`.

It exists as a **fallback**.  Forge's ControlNet works fine once the request is
well-formed — see the root `README.md` for the three payload mistakes (lower-case
`module`, a stripped `[hash]`, and black test frames) that used to make it look
inert.  This service is independent of Forge's code: it loads the `.pth`
ControlNet itself and passes the pre-rendered depth map straight to
`StableDiffusionControlNetPipeline`, so a Forge update cannot regress it.

Measured warm, 3-view 512² barrel at 12 steps: **8.4 s on Forge**, 10.2 s here.

## Start it

The service must run with the **Forge venv** interpreter, because that is where
the matching torch/diffusers/CUDA build lives.  Nothing is installed; the
packages are already in that venv (see
[`spz_ctl/requirements-ctl.txt`](spz_ctl/requirements-ctl.txt)).

```powershell
# from the repo root
.\scripts\start-controlnet-ctl.ps1
```

or, equivalently:

```powershell
# with the Forge venv on PATH, or SPZ_FORGE_VENV set to it
& "$env:SPZ_FORGE_VENV\Scripts\python.exe" `
  -m spz_ctl.serve --host 127.0.0.1 --port 7861
```

Useful flags: `--device cuda|cuda:0|cpu`, `--dtype auto|fp16|fp32|bf16`,
`--ckpt <file>`, `--controlnet <file>`, `--controlnet-name <name>`.  The
defaults point at:

* checkpoint — `...\webui\models\Stable-diffusion\realisticvisionv51_v51vae.safetensors`
* ControlNet — `...\webui\models\ControlNet\control_v11f1p_sd15_depth.pth`

Startup logs the model load time, the components' load times, the VAE scaling
factor (0.18215) and `torch.cuda.max_memory_allocated()`.  A warm start takes
about 2–4 s (3.3 s measured from a cold page cache on this machine) and peaks
at about 2.7 GiB of VRAM before any request.

## Use it from the CLI

```powershell
python -m spz_tex barrel.obj `
  -p "chipped green painted iron barrel with rust, game texture" `
  --views 3 --res 512 --atlas 1024 --steps 12 --cfg 5 `
  --host 127.0.0.1 --port 7861 --seed 20261125
```

`--mode auto` (the default) runs `spz_tex.probe.controlnet_active`: it generates
a gradient and its photometric inverse at 192 px and compares the two images.
On this service they differ, so the CLI selects `controlnet` mode.  Pass
`--mode controlnet --require-controlnet` to force conditioning and fail with
exit code 3 if the probe ever goes inert.  `--mode img2img` remains available
as the normals-seeded fallback.

## GPU sharing with Forge

The service reuses the **same weight files** as Forge, but it does not talk to
Forge and does not touch the Forge install directory.  It is a second
CUDA process, so:

* Do not run a Forge generation at the same time as a 1024 px multi-view
  ControlNet run on a 12 GB card if VRAM is tight.  The service uses attention
  slicing, VAE slicing and VAE tiling to stay small, but two SD1.5 stacks plus
  two CUDA contexts can still exhaust 12 GB.
* Forge may stay running on `:7860`; the service listens on `:7861`.  Idle
  VRAM use is only the loaded weights (~2.7 GiB peak during load, less at rest).
* Stopping the service (Ctrl+C) frees its VRAM; Forge is unaffected.

## Endpoints

| Route | Behaviour |
|---|---|
| `GET /internal/ping` | `{"status": "ok"}` |
| `GET /sdapi/v1/options` | checkpoint name + `sd_vae: "Automatic"` |
| `GET /sdapi/v1/sd-models` | one entry with `title`/`model_name`/`hash`/`filename` |
| `GET /controlnet/model_list` | `{"model_list": ["control_v11f1p_sd15_depth"]}` |
| `GET /controlnet/version` | `{"version": "spz-ctl 1.0.0"}` |
| `GET /sdapi/v1/progress` | static idle progress (`0.0`) |
| `POST /sdapi/v1/txt2img` | full generation, ControlNet from unit 0 |
| `POST /sdapi/v1/img2img` | `init_images[0]` + `denoising_strength`; optional `mask` (post-composite, see below) |
| `GET /sdapi/v1/interrogators` | `{"models": ["clip", "blip"]}` |
| `POST /sdapi/v1/interrogate` | `{"caption": "..."}` for a base64 PNG/JPEG |

`/sdapi/v1/interrogate` powers `spz-tex --auto-prompt` (via
`spz_tex.autoprompt`).  It accepts `image` as base64 with or without a
`data:image/...;base64,` prefix and `model` as `clip` (the default A1111 name)
or `blip`; any other name is rejected with HTTP 422.  **Both names run BLIP**
(`Salesforce/blip-image-captioning-base`): `clip` is only an API-compatibility
alias, because CLIP matches images to text but cannot caption one.

The first caption lazily downloads and loads the BLIP weights — about **1 GB**
from Hugging Face into `HF_HOME` — and logs the load time; later calls are
steady-state (well under a second for a 512² image on CUDA, fp16).  The model
stays in memory.  Captioning takes the same single inference lock as diffusion,
so it never interleaves with a generation on the GPU.  A failed download, a
missing `transformers`, or CUDA OOM returns **503** with an actionable detail
rather than crashing the service (bad input stays 422).

Only a **pre-rendered** control image is accepted.  The unit's `module`
(preprocessor), `resize_mode` and threshold fields are ignored by design; the
`image` is decoded from base64 (a `data:image/...;base64,` prefix is tolerated)
and conditioned on directly.  `enabled: false` or a null image means "no
ControlNet", not "fail".  `scheduler` wins over `scheduler_name`; the sampler
map is DPM++ 2M→`DPMSolverMultistepScheduler` (+ Karras when requested),
Euler a→`EulerAncestralDiscreteScheduler`, Euler→`EulerDiscreteScheduler`,
UniPC→`UniPCMultistepScheduler`, DDIM→`DDIMScheduler`; anything unknown falls
back to DPM++ 2M/Karras with a warning.

Inference is serialised with one lock: one request at a time, one image per
request (`batch_size`/`n_iter` are clamped to 1).  Every request is logged as a
single line with seed, size, steps, whether ControlNet was applied, its weight
and guidance range, elapsed seconds and peak VRAM.

### Masked img2img is a post-composite approximation

diffusers' plain `StableDiffusionImg2ImgPipeline` has no inpainting path, so a
`mask` cannot restrict sampling to a latent region.  Ignoring it silently would
be worse: `spz_tex.refine` and `spz_tex.grow` rely on the masked region being
repainted while the rest of the frame anchors the existing material.

This service therefore **samples the whole frame and composites the result
through the mask**:

```
out = feather(mask) * generated + (1 - feather(mask)) * init
```

`mask > 127` selects generated pixels, everything else keeps the init image.
The edge is softened with a Gaussian feather of `mask_blur` pixels (A1111's
default **4**, clamped to 0–64).  Pixels far outside the mask are bit-identical
to `init_images[0]`; the feather band is a smooth ramp.  `inpainting_mask_invert`
is honoured.  The response's
`info.extra_generation_params["Inpaint area"]` is
`"post-composite (approximate)"` so clients can tell this apart from true
inpainting.

Limitations, stated plainly:

* inside the mask the sampler still denoised a full-frame init, so context from
  outside the mask influences the result and fine structure cannot be invented
  from the mask alone;
* at a low denoising strength the masked region can stay close to the init
  image.  Hole-filling from a dark/empty background is therefore unreliable:
  `spz_tex --grow` on this backend still writes dark pixels into the holes even
  with a correct mask, because the sampler keeps the dark init inside it.
  Forge/A1111, which really re-noises the masked latent, does not have this
  failure mode; that is why `--grow` is experimental and off by default;
* `inpainting_fill` (original / latent noise / latent nothing) is a property of
  the latent and has **no** effect here;
* a `mask` without `init_images[0]` is **422** with a detail naming
  `init_images[0]`, because there is no txt2img inpainting route to fall back
  to.

**Forge/A1111 remains the reference backend for masked work.**  This path exists
so the fallback backend is honest and usable, not so it matches a true inpaint.

## Tests

The payload contract is torch-free and tested offline:

```powershell
python -m pytest tests/test_ctl_protocol.py tests/test_ctl_interrogate.py tests/test_ctl_mask.py -q
```

`tests/test_ctl_interrogate.py` monkeypatches the BLIP load/forward methods, so
it needs neither torch nor a download; it pins the 422/503 split and the shared
lock.  `tests/test_ctl_mask.py` pins the post-composite rule and the 422 for a
mask without an init image.

The whole suite (existing 39 + these) runs without a GPU:

```powershell
python -m pytest -q
```

## Model config note

`diffusers` reads the weights from the local files, but it derives the SD1.5
component configs and tokenizer vocabulary from the Hub the first time
(`runwayml/stable-diffusion-v1-5` and `lllyasviel/control_v11p_sd15_canny` —
about 1.5 MB of config/tokenizer files, no weights, cached under the usual
`~/.cache/huggingface` / `HF_HOME`).  Forge's suggested local
`webui\configs\v1-inference.yaml` does
**not** exist in this install, so it cannot be used as an offline
`original_config`.  If you move to a machine without network access, copy the
already-cached Hugging Face cache directory along with the weights.
