# MeesaReskin — `spz-tex`

*Anything you can model, you can reskin.*

`spz-tex` turns a text prompt into a baked texture on an arbitrary 3D asset:
a UV-mapped mesh, a mesh with no UVs at all (unwrapped automatically), a
gaussian-splat or point-cloud scan (reconstructed first), or a rigged,
animated GLB (retextured in place so the skeleton survives). It renders linear
depth maps from a ring of cameras around the model, sends each one to a local
Stable Diffusion WebUI as depth-ControlNet conditioning, then back-projects the
generated image into the mesh's UV atlas with a facing-weighted, order-
independent accumulation, a seam dilation pass and a gradient-domain seam
blend. The result is a normal textured GLB and/or OBJ, exported at the mesh's
original scale.

Because a server can advertise ControlNet and silently ignore it — and because
a malformed unit is dropped with an HTTP 200 and no error — the default
`--mode auto` first *proves* that conditioning actually works and otherwise
falls back to normals-seeded `img2img`.

**Licence:** AGPL-3.0-or-later. **Live documentation:**
<https://meesajarjar.github.io/MeesaReskin/>

This project is a Python reimplementation of the approach and much of the
behaviour of **StableProjectorz** by **Igor Aherne**
(<https://github.com/IgorAherne/StableProjectorz>, AGPL-3.0). The original
authors are credited and AGPL-3.0-or-later applies here. See
[`NOTICE`](NOTICE) and [§11](#11-licence-and-attribution).

---

## Contents

1. [What this is](#1-what-this-is)
2. [Install and requirements](#2-install-and-requirements)
3. [Quick start](#3-quick-start)
4. [Pipeline, and how it maps to StableProjectorz](#4-pipeline-and-how-it-maps-to-stableprojectorz)
5. [Inputs](#5-inputs)
6. [Options](#6-options)
7. [Evidence](#7-evidence)
8. [Honest limitations and known gaps](#8-honest-limitations-and-known-gaps)
9. [Bugs found along the way](#9-bugs-found-along-the-way)
10. [Tests](#10-tests)
11. [Licence and attribution](#11-licence-and-attribution)

---

## 1. What this is

A desktop AI texture-painting tool is not a game engine and not a library. You
load a 3D model, point a camera at it, generate an image with Stable Diffusion
that is conditioned on *that exact view*, and the app projects the result back
onto the mesh's UVs as a real baked texture. That is what StableProjectorz
does in Unity, and it is what `spz-tex` does from a command line in Python —
without Unity, without a GPU rasteriser, and without a project file.

The important insight — the thing that makes the pipeline portable at all — is
that **there is no depth-based 3D reconstruction**. Depth is rendered from the
existing mesh, used only as ControlNet conditioning and as a visibility mask.
The geometry never changes; only the texture does.

Everything is local-first. `spz-tex` is a client for a Stable Diffusion WebUI
(AUTOMATIC1111 or Forge) that you run yourself. There is no Stability,
Replicate or OpenAI API key anywhere in the codebase, and the test suite never
touches the network.

Two consequences follow from the design, and both are visible in the results
below:

* The tool needs a **UV layout**. Meshes with UVs are used as-is; meshes
  without are unwrapped with `xatlas` or a chart-bounded box projection; splats
  and point clouds are meshed with Poisson first.
* The tool can only paint what a camera saw. Unseen surfaces stay empty, and
  the honest fix is more views, not a better prompt.

### What the module map looks like

| Module | Responsibility | Notes |
|---|---|---|
| `spz_tex/ingest.py` | The front door: classify the input, unwrap, reconstruct splats, normalise to a common `MeshData` | reads PLY headers only; imports `open3d`/`xatlas`/`plyfile` lazily |
| `spz_tex/geometry.py` | Load, validate, unweld UV seams, UDIM tile detection and atlas packing, GLB + OBJ export | trimesh; exports at the model's original scale |
| `spz_tex/coverage.py` | Auto-framing and the whole-object camera sweep | n−2 ring at +12°, plus near-top and near-bottom poles |
| `spz_tex/camera.py` | View/projection matrices, project points, invert depth back to world space | linear depth convention, round-trip error 6.8e-4 |
| `spz_tex/renderer.py` | CPU rasteriser producing depth, world normals and world position per pixel | no backface culling; sub-pixel triangles culled in a prepass |
| `spz_tex/a1111.py`, `spz_tex/payload.py` | WebUI client, ControlNet unit, distilled-CFG handling, model discovery | one ControlNet unit, auto-picked depth model |
| `spz_tex/probe.py` | Detects whether the server actually honours ControlNet | gradient vs. its inverse, cached, never raises |
| `spz_tex/project.py` | The bake: UV-space rasterisation, visibility test, facing weight, seam dilation, seam blend | order-independent weighted average across views |
| `spz_tex/artmask.py` | Rejects the conditioning render's lavender backdrop inside the generated art | no StableProjectorz equivalent |
| `spz_tex/refine.py`, `grow.py`, `atlas_inpaint.py` | Gap fills in view space, autoregressive growth, atlas-space inpaint | all opt-in; see §7 |
| `spz_tex/aobake.py`, `harmonize.py`, `autoprompt.py`, `retopo.py`, `style.py` | AO bake, Reinhard harmonisation, BLIP captioning, decimation + transfer, prompt lock | measured individually in §7 |
| `spz_tex/glb_texture.py` | Splices a finished PNG into an existing GLB without touching the rig | the animated path |
| `spz_tex/uv_project.py` | Closed-form per-vertex UV projection (box / cylindrical / spherical) that never rebuilds the vertex buffer | for rigged GLBs that ship no UVs, where `xatlas` would break the skin |
| `spz_tex/cli.py` | Orchestration, progress, export, exit codes | injectable client, so tests run offline |
| `spz_ctl/` | Optional standalone depth-ControlNet service — FastAPI + diffusers, run from Forge's venv on `:7861` | fallback that cannot be broken by a Forge update |

## 2. Install and requirements

```console
git clone https://github.com/MeesaJarJar/MeesaReskin.git
cd MeesaReskin
pip install -e .
```

`python -m spz_tex …` is equivalent to `spz-tex …`.

| | |
|---|---|
| Runtime | Python ≥ 3.10 (tested on 3.12); all geometry is pure CPU — no GPU except for diffusion |
| Core | `numpy`, `trimesh`, `pillow`, `requests` |
| Installable extras | `xatlas` (unwrapping), `open3d` (Poisson / quadric), `plyfile` (splats), `scipy` (retopo transfer) — imported lazily, so a plain mesh run never touches them |
| Test-only | `pytest`, `ruff`, `pygltflib` (verifies rigged-GLB surgery), `fastapi` + `httpx` (the `spz_ctl` routes) |
| Backends | A1111/Forge on `:7860`, or the bundled `spz_ctl` FastAPI + diffusers service on `:7861` |
| Rendering | own numpy rasteriser and soft preview renderer; Blender/Cycles only for the documentation sheets |

A 2048² atlas bake needs no GPU of its own — the rasteriser is CPU/numpy.
`--retopo` additionally needs `scipy` (the KD-tree transfer imports
`scipy.spatial.cKDTree` lazily, so nothing else pays for it); a plain
`pip install -e .` does not pull it in.

You also need:

* A local **AUTOMATIC1111 / Forge WebUI** started with `--api`, on
  `http://127.0.0.1:7860` by default (`--host`/`--port`, or `SPZ_BACKEND_URL`
  for the maintenance scripts).
* Optionally but strongly recommended, the **sd-webui-controlnet** extension
  with at least one **depth** model, e.g. `control_v11f1p_sd15_depth` (SD1.5)
  or an SDXL depth ControlNet that matches the loaded checkpoint. The model is
  auto-picked by name unless you pass `--controlnet-model`. Without working
  ControlNet, `--mode auto` falls back to `img2img`.
* For the optional `spz_ctl` service: a torch-capable interpreter (normally the
  Forge venv) — see [`README-ctl.md`](README-ctl.md). Point `SPZ_FORGE_VENV` at
  it and `scripts/start-controlnet-ctl.ps1` will use it.

`pip install -e .[dev]` adds `pytest` and `ruff`.

## 3. Quick start

Three commands. The first is a mesh, the second a splat, the third a rigged
GLB.

```console
# 1. a mesh: six views, 1024 px renders, 2048 px atlas, GLB + OBJ out
spz-tex barrel.obj -p "weathered green enamel with rust" \
    --style "weathered green enamel with rust" --views 6

# 2. a gaussian splat / point cloud: Poisson-mesh it, unwrap, bake
spz-tex bag.ply -p "worn brown leather with brass hardware" \
    --atlas 1024 --retopo 20000

# 3. a rigged, animated GLB: bake into its own UVs, then splice the PNG back
python -m spz_tex pig_rigged.glb -p "pink domestic pig skin, fine sparse bristles" \
    --views 8 --res 1024 --atlas 2048 --steps 18 --cfg 6 --seed 20261128 --ao
python -c "from spz_tex.glb_texture import replace_texture; \
replace_texture('pig_rigged.glb', 'asset.png', 'pig_pink.glb')"
```

Useful first runs, no GPU needed:

```console
# render and save the depth maps only; never touches the API
spz-tex barrel.obj -p "rusted iron barrel, game texture" --dry-run

# force img2img (e.g. a server whose ControlNet is broken), softer resample
spz-tex barrel.obj -p "chipped green paint" --mode img2img --denoise 0.55

# cheaper preview, GLB only, explicit output and kept intermediates
spz-tex hero.glb -p "mossy stone" --views 3 --res 512 --atlas 1024 \
    --steps 12 --format glb -o build/hero_textured --keep-work
```

The run writes its atlas to `work/<mesh stem>/atlas.png`. For the animated
path, **that file is the payload** — copy or rename it to `asset.png` before
calling `replace_texture`.

## 3.1 Sample assets (`out/`)

Every model discussed in this document is committed, so results can be opened without running diffusion:

| file | what | MB |
|---|---|---:|
| `barrel_textured.glb` / `.obj` / `.mtl` / `.png` | worked example - green steel drum, then oak | 0.7 |
| `pig_rigged.glb` | the source rigged pig (skinned, 7 clips) | 6.0 |
| `pig_pink.glb` / `pig_boar.glb` / `pig_berkshire.glb` / `pig_mangalitsa.glb` / `pig_muddy.glb` | five pig hides, rig preserved | 10.4-11.0 |
| `chiennoir_dog_fly_rigged.glb` | the source black dog (skinned, 8 clips incl. `Fly`) | 19.5 |
| `wolf_grey.glb` / `wolf_arctic.glb` / `wolf_black.glb` / `wolf_red.glb` / `wolf_husky.glb` | five wolf/husky coats, rig preserved | 24.0-25.6 |
| `dog_textured.glb` | the UV-less dog, projected UVs + spliced texture | 8.5 |

Committed directly rather than through Git LFS, so a clone is about 230 MB. The two untextured source rigs were supplied by the repository owner, who asserts the right to redistribute them; see `NOTICE` - the derived files embed that geometry, and anyone reusing them must check the underlying model licences.

## 4. Pipeline, and how it maps to StableProjectorz

```text
 mesh / splat / point cloud
     │
     ▼
 load_any  ──► build_uv_layout ──► plan_views
 (sniff,       (UDIM tiles →        (azimuth ring +
  unwrap,       one atlas,           top/bottom pole
  per-vertex    coverage mask)       cameras, framing,
  UVs,                               near/far planes)
  normalise)
     │
     │  for every view, in order:
     │      render_view ──► as_controlnet_depth ──► GenerationRequest
     │          │                                        │
     │          │                                        ▼
     │          │                          A1111/Forge + depth ControlNet
     │          │                                        │
     │          ▼                                        ▼
     │      depth PNG (--save-views / --dry-run)   generated image
     │                                                   │
     └──────────────────────────► UvBaker.add ◄──────────┘
                                    │  depth-tested, facing-weighted,
                                    │  order-independent weighted average
                                    ▼
                        UvBaker.result ──► seam dilation
                                    │
                                    ▼
                         seam blend (default on) ──► AO (--ao)
                                    │
                                    ▼
                        atlas.png in the work dir
                                    │
                     denormalize_vertices (undo normalisation)
                                    │
                                    ▼
                        export_glb / export_obj
```

With `--mode img2img` (including an `auto` fallback) the conditioning row
changes: the camera-space **normals** render becomes the `img2img` initial
image and no ControlNet unit is sent; the bake, atlas and export stages are
identical.

![The whole pipeline in four frames: depth map, normals render, generated art, baked atlas](docs/img/10-overview.jpg)

*Depth is rendered from the mesh (top left) and is what a working ControlNet
conditions on. Because this particular server ignored ControlNet, the tool
feeds the camera-space normals render (top right) to `img2img` instead. The
model returns a painted vessel (bottom left) which is baked into UV space
(bottom right) — the islands are the barrel's own unwrap, and the right-hand
band is the part of the atlas no camera saw, so it stays empty.*

### The two tricks worth stealing

* **UV-space projection, not screen-space splatting.** Triangles are rasterised
  using their UVs as screen coordinates; each texel interpolates a world
  position, projects back into the rendered view, and is weighted by
  `dot(normal, to_camera)^n`. That is a texture bake — no holes, correct on
  oblique angles.
* **Weighted multi-POV accumulation.** Several camera angles write into the
  same atlas and are blended by facing weight, so the back of the model gets
  covered without hard seams. A 5 px dilation pass then bleeds colour across
  island borders.

### How it maps to StableProjectorz internals

The reference is StableProjectorz **v2.4.5** (Unity 6.2, Built-in Render
Pipeline, C#/HLSL). Everything in the right-hand column below describes *that*
codebase, not MeesaReskin; the left-hand column is where this project
reimplements the same behaviour in Python. The pipeline is a CPU/numpy port of
its projection stack, split into small, independently testable stages:

| spz-tex | StableProjectorz |
|---|---|
| `spz_tex/camera.py` + `spz_tex/renderer.py` (`depth01 = (distance - near) / (far - near)`) | `Depth_UserCamera` depth encoding: linear ramp, 0 at the near plane, 1 at the far plane — what depth ControlNet was trained on |
| `spz_tex/payload.py` | `SD_Generate_PayloadMaker` / `SD_JSON_Payloads`: prompt, sampler/scheduler, a single ControlNet unit with `module = "None"` |
| `spz_tex/project.py` (`UvBaker.add`) | `ProjectionShader` / `MultiProjectionShader` / `Objects_Renderer_MGR`: per-view weight `dot(normal, to_eye) ** facing_power`, depth-based visibility, and a weighted-average accumulation (`color_sum / weight_sum`) over all views |
| `spz_tex/project.py` (`dilate_rgb`, called from `UvBaker.result`) | `TextureTools/Dilation/TextureDilation` + `Objects_Renderer_MGR.AntiSeams_maybe`: bleed written texels into the background by 5 px so bilinear filtering does not sample the atlas background |
| `spz_tex/geometry.py` | UV/UDIM layout and asset export (`RenderUdims`-style tile packing, flattened into one atlas); authored hard-edge normals are preserved instead of welded, and sources without normals get 40° crease-aware normals |
| `spz_tex/artmask.py` | no StableProjectorz equivalent: rejects the conditioning render's lavender backdrop inside the generated art (`b > r + 25 and b > 110`) so SD's drifted background is never projected onto the mesh, then fills the UV holes it exposes from surrounding texels |

Deliberate differences: the baker averages over all views in floating point
instead of alpha-blending successive draws in order, the rasteriser is CPU-only
(numpy) instead of OpenGL, and the interactive editor features (brush mask,
tint opacity, HSV/contrast post-process, inpaint mask) are not implemented.

## 5. Inputs

The ingestion front door classifies the input before rendering. A mesh that
already has UVs takes the original fast path; everything else is converted to
the same `MeshData` the render/bake/export stages already consume.

| Input | Behaviour | Measured |
|---|---|---|
| Mesh with UVs | unchanged fast path; `xatlas`/`open3d` never imported | existing pipeline |
| Mesh without UVs | `xatlas` parametrisation automatically (`--unwrap auto`) | 25 ms on the barrel, 28 charts, coherent bake |
| Point cloud / 3DGS `.ply` or `.splat` | outlier + opacity filter → open3d normals → Poisson → density trim → decimate (250k faces) → box unwrap | 150k points → 248k faces ~16 s; 16 charts; unwrap 0.7 s |
| Animated / skinned GLB | bake into the authored UVs, splice only the PNG back | 49,732 verts / 79,990 tris preserved, 7 clips intact |

### 5.1 Classification reads only the header

`sniff()` classifies by reading only the PLY header, never the payload, so
routing a 1 GB scan is cheap. A PLY whose vertex element carries gaussian
properties (`f_dc_*`, `opacity`, `scale_*`, `rot_*`) is a splat; one with faces
is a mesh; one with only vertices is a point cloud. `.splat` is **not** a PLY:
it uses the raw 32-byte record layout — `x, y, z` float32, `scale` float3,
`rgba` uint8[4], `rot` uint8[4] — and a file whose size is not a multiple of 32
raises a clear error naming that layout.

3DGS opacity is treated as a sigmoid logit when values fall outside [0, 1].
`--splat-opacity-min` (default `0.05`, `none` to disable) drops splats below
the threshold, `--splat-points` (400000) caps the points fed to Poisson and
`--splat-depth` (9) sets its octree depth.

### 5.2 Why reconstructions use box projection

Chart algorithms shred marching-cubes surfaces. On the reconstructed bag,
`xatlas` gave 7,559 charts (median 3 faces), Blender's Smart UV Project 31,055,
and Blender's voxel remesh crashed on that mesh. Box projection — one per-face
dominant axis packed into a 3×2 atlas — cannot fragment: 16 charts in 0.7 s.
The trade-off is that it is non-injective (22% of UV texels are claimed by
opposing layers) and has ~5 projection seams. `--unwrap-strategy auto` skips the
xatlas trial for Poisson reconstructions and goes straight to the box; force
`xatlas` or `box` to override.

### 5.3 The inside-out bug

Poisson inherits the sign of the estimated point normals. On the bag it returned
the surface with signed volume −800,754 and only 26.2% of faces outward, so the
baker's `facing > 0` gate discarded ~72% of the visible surface and produced
confetti. `points_to_mesh` now flips any connected shell with negative signed
volume (deterministic, ~0.2 s at 248k faces), with two regression tests.
Coverage went 29.1% → 77.3%, painted texels per face 0.35 → 0.94, and texels
below 1% median weight fell from 3.9% to 0.9%.

![Atlas baked from a Poisson reconstruction before and after fixing inverted normals](docs/img/22-splat.jpg)

*The splat bug, before and after. Left: confetti — small blocky colour squares.
Right: six continuous panels. The cause was not the unwrap, the bake or the
art: the Poisson mesh came back inside-out, so the baker discarded most of the
visible surface and kept only crease noise. Flipping each shell whose signed
volume is negative fixed it.*

### 5.4 Guidance

Use a 2048 atlas for reconstructed inputs; at 1024 there is under one painted
texel per face. Expect Poisson to invent surfaces: thin or detached structures
fuse or vanish, so splats of foliage or fences are out of scope.

### 5.5 Animated and skinned models

A normal export writes a **static** mesh. The glTF exporter builds fresh nodes,
accessors and one material, so a rigged input comes back with its skeleton and
every animation clip dropped. Nothing in the metrics notices: coverage and
`seam_disagreement` describe the atlas, and the atlas is correct — the asset is
what is gone.

For rigged assets the useful operation is different, so the work splits in two:

1. Bake the hide into the model's **authored UVs** (no unwrap, no retopology,
   no mesh rewrite).
2. Splice only the finished PNG back into the original container.

`spz_tex/glb_texture.py` →
`replace_texture(glb_in, png_in, glb_out, *, image_index=0, material=None)`
appends the PNG as a new 4-byte-aligned bufferView at the end of the BIN chunk
(every existing view keeps its byte offset), repoints `images[i].bufferView` at
it, forces `mimeType="image/png"` and clears any `uri`, then writes the
container atomically (temp file + `os.replace`).

It does not trust itself: the written file is re-parsed, both with a minimal
dependency-free chunk reader and with `pygltflib`, and animations, skins and
their joints, nodes, accessors, primitive vertex/triangle counts and material
assignments are re-verified against a pre-write snapshot. The new bufferView is
also read back and compared to the PNG bytes. A failed check deletes the output
instead of leaving a half-valid asset that looks usable. It returns
`{"animations", "skins", "bytes_in", "bytes_out"}` measured on the written file.

`GlbTextureError` (a `ValueError`) is raised for a missing image array, an
out-of-range `image_index`, a non-PNG replacement, a non-GLB or multi-buffer
container, and a missing input file. Only the 12-byte PNG signature and the
`IHDR` chunk are validated; the PNG is never re-encoded, so the baked pixels
reach the GPU unchanged. `material=` is optional: `None` leaves every
assignment exactly as authored, which is what an in-place hide swap wants.

Constraints:

* **`--unwrap never`.** An unwrap is a new parametrisation: it renumbers
  vertices and rewrites `TEXCOORD_0`, so `JOINTS_0`/`WEIGHTS_0` no longer line
  up with the vertices they weight. Since a rigged GLB is already UV-mapped,
  `auto` would skip the unwrap anyway; `never` guarantees it and fails loudly
  (exit 2) instead of silently breaking the rig.
* **No `--retopo`.** Retopology has the same cause and a stronger effect: it
  rebuilds the mesh and re-unwraps, producing geometry with no skin bindings
  and no clips at all.
* The exporter still runs, so the run also leaves a static
  `./out/pig_rigged_textured.glb`. Ignore it; splice the atlas, not that GLB.
* **A rigged GLB with no UVs at all** cannot go through `--unwrap` either,
  because any unwrap renumbers vertices. `spz_tex.uv_project` is the library
  fallback: `project_uvs()` computes one closed-form UV per existing vertex
  (box, cylindrical or spherical), and `add_uvs()` / `attach_texture()` write
  it into the container as one extra accessor while re-verifying that the skin,
  joints and every animation survive. The trade-off is geometric: axis
  projection varies texel density and introduces seams where vertices land in
  different cells.

## 6. Options

| Option | Default | Meaning |
|---|---|---|
| `mesh` | – | input mesh, point cloud or 3DGS splat (OBJ, GLB, PLY, STL, `.splat`, ...); it is never modified |
| `-p/--prompt` | required¹ | positive prompt describing the surface texture |
| `-n/--negative` | `low quality, blurry, jpeg artifacts, watermark, text, signature, deformed, seam, stretched, person, human, human body, people, nude, naked, woman, man, portrait` | negative prompt; passing `--negative` replaces the whole string, so repeat any terms of the default you still want (see [content safety](#715-content-safety)) |
| `-o/--output` | `./out/<mesh stem>_textured` | output directory or stem. A value with no extension that is an existing directory or ends with a path separator receives `<mesh stem>_textured` inside it (`-o out/` → `out/<mesh stem>_textured`); anything else is the stem (`-o hero.glb` writes `hero.glb`) |
| `--format` | `both` | export format: `glb`, `obj` or `both` |
| `--mode` | `auto` | `auto`, `controlnet` or `img2img` (see below) |
| `--denoise` | `0.70` | img2img denoising strength, used in img2img mode only |
| `--views` | `6` | number of cameras around the model, or `auto` to keep adding cameras until the planned surface area reaches `--target-coverage` |
| `--target-coverage` | `0.95` | *planned surface area* that `--views auto` aims for, in [0, 1] |
| `--refine` | `0` | gap-filling passes after the base sweep; off by default (see [refine](#781-refine-passes-are-not-a-default)) |
| `--refine-denoise` | `0.75` | img2img strength inside the refine gap mask |
| `--seam-blend` / `--no-seam-blend` | on | relax the colour step at view boundaries after the final bake |
| `--seam-band` | `3` | half-width in atlas texels of the seam-blend band; `0` is a no-op |
| `--harmonize` | off | Reinhard-match each view's colour to the atlas already baked before projecting it |
| `--auto-prompt` | off | caption the mesh with the backend interrogator and use it when `-p` is empty; an explicit prompt still wins, and the caption is printed for editing |
| `--ao` | off | bake ambient occlusion and multiply it into the atlas, writing `<out>_AO.png` |
| `--ao-res` | `512` | AO bake resolution in pixels |
| `--ao-strength` | `0.7` | AO darkening strength in [0, 1] |
| `--grow` | off | EXPERIMENTAL: sequential growth — each view continues the atlas painted so far through a masked `img2img` request; use Forge, the `spz_ctl` fallback leaves the masked holes dark |
| `--grow-denoise` | `0.92` | img2img strength for `--grow` holes; coupled to `inpainting_fill` and must be changed with it |
| `--retopo` | `0` (off) | after the final atlas, quadric-decimate and re-unwrap to `N` faces, then transfer the existing bake by nearest-surface lookup; no new diffusion, and `--dry-run` is rejected because there is no atlas to transfer |
| `--retopo-samples` | `400000` | surface samples used by the retopo texture transfer |
| `--atlas-inpaint` | off | EXPERIMENTAL: one masked `img2img` pass over the finished atlas to repaint empty texels (or low-confidence texels and seams with `--atlas-inpaint-mode all`); it has no depth context and can paint scenery into large holes |
| `--atlas-inpaint-denoise` | `0.6` | img2img strength for `--atlas-inpaint`; deliberately below the module's 0.9, which repaints large holes from scratch |
| `--atlas-inpaint-mode` | `holes` | which texels `--atlas-inpaint` repaints: `holes` = empty texels only; `all` = empty + low-confidence texels + view seams |
| `--style` | empty | extra material/style text appended to the prompt shared by every view; the style lock is on regardless |
| `--no-style-lock` | off | send `--prompt`/`--negative` verbatim instead of composing the shared material lock and consistency negatives |
| `--res` | `1024` | render and generation resolution in pixels |
| `--atlas` | `2048` | baked texture atlas size in pixels |
| `--unwrap` | `auto` | unwrap UV-less inputs: `auto` unwraps only when the input has no UVs, `always` re-unwraps even UV-mapped meshes, `never` fails instead |
| `--unwrap-strategy` | `auto` | `auto` tries xatlas and falls back to the chart-bounded box projection when xatlas fragments the surface (and skips the xatlas trial for Poisson reconstructions); `xatlas` or `box` forces one path |
| `--splat-depth` | `9` | Poisson octree depth used to mesh point clouds/splats; higher is more detailed but slower |
| `--splat-points` | `400000` | deterministic cap on the points fed to Poisson for point-cloud/splat input |
| `--splat-opacity-min` | `0.05` | drop splats with opacity below `P` (0..1, or `none` to keep all); ignored for inputs without an opacity property |
| `--steps` | `28` | sampling steps per view |
| `--cfg` | `7.0` | classifier-free guidance scale |
| `--sampler` | `DPM++ 2M` | A1111 sampler name |
| `--scheduler` | `Karras` | A1111 scheduler name, sent as `scheduler` |
| `--seed` | random | random seed, chosen once and reused for every view; omitted means pick a random one |
| `--control-weight` | `0.85` | ControlNet conditioning weight |
| `--control-guidance-end` | `1.0` | fraction of steps at which ControlNet stops |
| `--controlnet-model` | auto-pick | depth ControlNet model name; the `[hash]` suffix is preserved |
| `--no-probe` | off | skip the ControlNet liveness probe; in `auto` this means "trust ControlNet" (incompatible with `--require-controlnet`) |
| `--require-controlnet` | off | probe even in `controlnet` mode and exit 3 if ControlNet is inert |
| `--facing-power` | `2.0` | exponent of the facing falloff used when baking |
| `--dilate` | `5` | seam dilation radius in atlas texels |
| `--no-art-mask` | off | bake the generated art's conditioning backdrop (blue/lavender) onto the mesh instead of rejecting it; masking is on by default |
| `--depth-contrast` | `1.0` | near-plane contrast boost for depth maps, 1.0 = plain ramp |
| `--host` | `127.0.0.1` | A1111/Forge host |
| `--port` | `7860` | A1111/Forge port |
| `--timeout` | `900` | generation request timeout in seconds |
| `--work-dir` | `./work/<mesh stem>` | directory for intermediates |
| `--keep-work` | off | keep intermediate files (default: keep only on failure, and always with `--verbose` or `--dry-run`) |
| `--save-views` | off | write every generated image and depth map into the work dir |
| `--preview` / `--no-preview` | on | write `<out>_preview.png`, a four-view lit orbit contact sheet |
| `--preview-gif` | off | also write `<out>_turntable.gif`, an orbit animation |
| `--pbr` | off | derive and write roughness/height/metallic maps next to the texture |
| `--udim-files` | off | write per-UDIM side-car PNGs plus a JSON texture manifest |
| `--ip-adapter` | off | add an IP-Adapter reference unit (first view as reference); fails with a clear message when the server has no IP-Adapter module |
| `--dry-run` | off | render and save depth maps, then stop without touching the API |
| `--background` | `#181818` | atlas background colour as `#RRGGBB` or `r,g,b` |
| `-v/--verbose` | off | per-view logging and a traceback on unexpected errors |
| `--version` | – | show program's version number and exit |

¹ Required unless `--auto-prompt` is passed and the backend can caption the
mesh.

Exit codes: `0` success, `2` bad input (mesh/UVs/options), `3` backend/API
failure, `1` anything unexpected.

### 6.1 Modes

`--mode` picks how each camera view is conditioned:

| Mode | What is sent | When to use |
|---|---|---|
| `auto` (default) | A cheap probe decides between the two modes below | Normal use. Survives a broken or missing ControlNet |
| `controlnet` | The rendered depth map as a depth-ControlNet unit (`module = "None"`, one unit, `pixel_perfect`) | You know depth ControlNet works |
| `img2img` | `init_image` = the camera-space **normals** render at `--res`, `denoising_strength = --denoise`; no ControlNet unit, no `alwayson_scripts` block at all | A server that ignores ControlNet, or when you want a cheaper pass without depth conditioning |

`auto` runs `spz_tex.probe.controlnet_active` once per `(server, model)` before
the first view unless `--no-probe` is passed. The probe sends two 3-step,
192 px generations that differ **only** in the control image: a smooth vertical
gradient and its photometric inverse. Identical or near-identical results
(mean absolute difference ≤ 1/255) prove that the conditioning image has no
influence, because a seed-locked sampler with active ControlNet cannot produce
the same image from a fully inverted conditioning map. A warm server answers in
about a second; the probe time is reported once in the summary and never counted
in the per-view timings.

`--require-controlnet` probes even in `controlnet` mode and exits with code 3
instead of falling back. `--no-probe` skips the probe entirely, so `auto`
behaves like `controlnet`.

### 6.2 Recommended backend: Forge `:7860`, fallback `spz_ctl`

**Use Forge on `:7860`.** It needs no second process, shares the WebUI's loaded
checkpoint and ControlNet, and is faster: a 3-view 512² barrel run takes 5.7 s
there against 7.4 s on the standalone service (the first measurements on this
pair were 41.5 s and 64.6 s). The probe is cheap on both — 0.6 s warm on Forge,
0.4 s on the standalone.

`spz_ctl` remains the fallback. It loads the same checkpoint and depth
ControlNet directly with diffusers and exposes the same API subset on port
**7861**, so a Forge update cannot break it:

```powershell
.\scripts\start-controlnet-ctl.ps1     # Forge venv python, :7861, reads Forge's weights
python -m spz_tex barrel.obj -p "chipped green painted iron barrel with rust" --port 7861
```

`--mode auto` probes whichever server it is pointed at and reports
`ControlNet active`. See [`README-ctl.md`](README-ctl.md) for startup flags, the
endpoint list, VRAM guidance and the exact sampler mapping.

**Never accept a black control image as evidence.** A solid black frame is a
false negative on a healthy Forge: it trips the same `unit_image_fg is None`
comparison and looks exactly like inert ControlNet. Any acceptance test must use
a gradient (the built-in probe does) or a real depth map.

## 7. Evidence

Every image below is real output from a single machine, not a mockup. Unless
stated otherwise the runs use seed `20261125`, checkpoint
`realisticvisionv51_v51vae [5acf2d4c43]`, sampler `DPM++ 2M`, scheduler
`Karras`, and `barrel.obj` from StableProjectorz's own test meshes (259 verts,
366 faces).

### 7.1 What the geometry passes look like

![Linear depth map of the barrel](docs/img/01-depth.png)

*Depth, 512². Linear near→far ramp, exactly the encoding StableProjectorz's
`Depth_UserCamera` produces and ControlNet was trained on.
0.0 = near plane · 1.0 = far · background exactly 0*

![Camera-space normals render](docs/img/02-normals.png)

*Normals, camera-relative. Encoded as `0.5·(n+1)` per channel. Used as the
`img2img` init image, and also a valid ControlNet input on a working server.
background `(128,128,255)` · surface varies blue→magenta→cyan*

### 7.2 What happens when conditioning is missing

Same mesh, same camera, same seed, same prompt. The only difference is that the
left image was generated with the normals render as an init image, and the right
one was generated through the ControlNet path that this server silently
discarded.

![Generated art via img2img from normals, denoise 0.70](docs/img/03-art-img2img.png)

*`img2img`, denoise 0.70. Riveted, painted metal that roughly follows the
silhouette — though at 0.70 it also invents sky and a ground plane.
mean |art − normals| 47–54 / 255 · edge corr 0.02*

![Generated art with dead ControlNet](docs/img/04-art-txt2img.png)

*Dead ControlNet, plain txt2img. A complete scene: barrel in a grassy field
with a vignette. Nothing in it knows where the object is.
mean |art − normals| 95–96 / 255 · edge corr −0.02*

![UV atlas baked from the dead-ControlNet run, showing grass and horizon smeared into the islands](docs/img/06-atlas-dead-controlnet.png)

*Why that matters, baked. Projecting the geometry-blind image writes three
copies of the whole barrel-plus-grass into the UV islands. Horizon and sky end
up as texture. This is the failure the probe exists to prevent — and the reason
the tool refuses to pretend ControlNet worked.*

### 7.3 The denoise compromise

This sweep documents the fallback path, taken before the ControlNet payload was
fixed: without conditioning, denoise has to do two jobs at once — keep the
object's shape, and replace the blue/purple normals with actual material. Those
pull in opposite directions. With depth ControlNet working, the shape no longer
depends on denoise, so the trade-off largely disappears.

![Three atlases side by side at denoise 0.55, 0.70 and 0.85](docs/img/07-denoise-sweep.jpg)

*The sweep, left to right. 0.55 keeps the geometry almost perfectly but barely
paints — it is mostly normal-map colour, unusable as a texture. 0.70 is the
default: recognisable painted metal, some scene bleed. 0.85 re-imagines whole
barrels and a wooden background; the silhouette is gone.*

| Run | mean \|art − normals\| | Sobel edge corr. | Atlas mean RGB | Read |
|---|---|---|---|---|
| img2img 0.55 | 12.0–12.6 | 0.25–0.36 | 112, 106, 196 | most shape-faithful, but it is a normal map, not a texture |
| img2img 0.70 | 47.2–53.6 | −0.005 … 0.022 | 90, 75, 100 | the usable compromise — what the default picks |
| img2img 0.85 | 73.9–78.1 | −0.043 … 0.016 | 97, 86, 78 | object re-invented |
| dead ControlNet | 95.5–96.2 | −0.024 | 120, 115, 96 | geometry-blind; worst of all four |

Honest reading: on the fallback path, no denoise value both preserves the shape
and produces a clean material — 0.70 is the least-bad point, not a good point.
That is exactly why fixing the ControlNet payload mattered more than any tuning
here: once depth conditioning actually arrives, the silhouette stops being
denoise's job.

### 7.4 Proof that conditioning is real

![Depth map, depth-conditioned result, and inverted-control result side by side](docs/img/15-depth-conditioning-proof.jpg)

*Identical prompt, seed, sampler and step count — only the control image
changes. Left: the actual linear depth render of the barrel that the pipeline
feeds in. Middle: the result, following the object's shape. Right: the same
request with the depth map inverted, which does not.*

Before the payload fix, Forge returned byte-identical pixels for these cases,
because it was parsing the unit, writing it into `info`, and then discarding it.
After the fix, a gradient and its inverse differ by **30.5/255** on Forge and
**30.3/255** on the standalone service; the real depth map versus its inverse
differ by **88.8/255**.

### 7.5 A whole object: six views, 2048 atlas

![Baked leather bag atlas with brass buckles and stitching](docs/img/08-bag-hero.jpg)

*`travellers_leather_bag.obj` — 2,306 faces, 6 cameras, 1024² per view, 16
steps. Leather panels, stitched seams, straps and brass buckles all land in the
right islands, and the multi-view blend covers front, back and both sides.
Regions the diffusion pass left as backdrop are rejected by the art mask and
filled from neighbouring leather rather than baked as lavender.
185 s total · ~29 s generation per view · 0.5 s bake per view · 86.8% atlas
coverage · 73.4% non-background texels*

![Barrel atlas at denoise 0.70 with three views blended](docs/img/05-atlas-img2img-070.png)

*Barrel, 3 views, same settings at 512². The barrel is rotationally symmetric,
so three cameras see only ~74% of its surface — the right-hand third of the
atlas is legitimately empty. Note the sky and sand from the generated art
continuing into the lower island.
14.7 s · 53.3% atlas coverage · 36.7% non-background texels*

### 7.6 UDIM models

![Three UDIM tiles flattened into a 2x2 atlas](docs/img/09-udim-atlas.png)

*Three UDIM tiles, flattened into one 2×2 atlas. The source model uses tiles
1001–1003; each is packed into a quadrant and the exported GLB's UVs are
remapped into `[0.008, 0.992]`. The result is smeared because this sphere's
polar UV unwrap stretches badly — an artefact of the source mesh, not the
projection. Shown for completeness rather than as a beauty shot.
13.4 s · 3 views · 80.7% atlas coverage*

### 7.7 The result, on the model

An atlas proves the bake is correct; only a lit render proves the model actually
wears it. These are the exported `.glb` files from runs using real depth
ControlNet, imported into Blender and rendered with Cycles on a neutral studio
setup — four orbit angles, camera-framed from the bounding box, no
post-processing beyond exposure.

![Four orbit renders of the leather bag with the generated texture applied](docs/img/12-render-bag.jpg)

*Leather bag, 2,306 faces, six views, real depth ControlNet. This is the result
worth judging the tool by: coherent brown leather across all four angles, brass
buckles, straps and stitching landing on the panels they belong to, and the
silhouette respected rather than re-imagined.*

*Hard edges survive. Buckles and panel seams read as creases because the loader
keeps the file's 1,527 authored normals instead of averaging them into 1,190
smooth ones.*

*Remaining defects: adjacent views disagree about where the hardware sits, and
the facing-weighted bake blends that disagreement into dark smears around the
front-left buckle; the bottom edge blows out to white where a bright texel meets
the studio light. Six views give coverage, not agreement.
86.5% atlas coverage · 105.6 s · art mask rejected 0.5% of texels*

![Four orbit renders of the barrel with green paint and rust, correctly mapped](docs/img/11-render-barrel.jpg)

*The same pipeline, now conditioned on depth — barrel, three views. Green enamel
and rust follow the staves and sit on the iron hoops at every angle; the rim,
the mid-band spikes and the silhouette are the mesh's own. Compare this with the
pre-ControlNet renders: the iridescent smearing and the invented "holes" are
gone, because the diffusion pass was shown the depth silhouette instead of
guessing it.*

*Remaining defects: a visible seam stripe at azimuth 0 where the three views
meet, a painted-on bung/spout on the top face that belongs to no mesh part, and
the underside still bare at three views.
54.8% coverage · 8.4 s warm (41 s cold) · 12 steps · seed 20261125*

![Side-by-side render: depth ControlNet versus img2img fallback](docs/img/13-render-compare.jpg)

*Conditioning versus fallback, on the object. Left: depth ControlNet, which
holds the barrel's bands and silhouette. Right: the `img2img` path used when no
ControlNet is available — it keeps normal-map colour and drifts off the shape.
On this mesh the fallback also collapses coverage from 54.8% to 17.9%, because
the art mask rejects most of what it produces.*

![Twelve-frame turntable of the texture-mapped barrel](docs/img/14-turntable.gif)

*Turntable, twelve frames. The rotation shows where the three camera views meet:
mostly continuous, with a seam stripe and the bare underside. More coverage
still needs more views — better conditioning does not invent geometry it never
saw. 480 px.*

The renders earned their keep — they found three bugs the atlas could not show:
the chrome export, the welded-away normals and the baked backdrop (see §9).

### 7.8 Bake-off: what actually improved

Five configurations × three meshes, fifteen runs, one seed (2026-11-26, Forge on
`:7860`, SD1.5 `realisticvisionv51`, seed `20261125`) — scored on metrics that
do not reward brightness. Cells are `coverage` / `seam_disagreement`; higher
coverage and lower seam are better, and `gens` is the generations per mesh
(barrel / bag / cauldron) — the cost axis. Full per-mesh data:
[`bench/RESULTS.md`](bench/RESULTS.md).

`coverage`, `bare_area` and `edge_energy` are geometric or photometric.
`seam_disagreement` compares chromaticity (RGB normalised by luma) across atlas
texels where the dominant contributing view changes, divided by the same
statistic inside a single view: **1.0 means view boundaries are no worse than
interiors**, and a per-view flat-colour atlas scores ≈ 165 on the same metric, so
it genuinely localises disagreement. Raw mean RGB would have measured the light
rig, not the material.

![Five configs of the barrel side by side labelled with coverage and seam metrics](docs/img/16-bakeoff.jpg)

*`barrel.obj`, one camera each, 12 steps, atlas 2048. The differences are real
but small — which is the honest result. The cheap path (3 views + 3 refine
passes) is visibly the weakest at the crown, and costs the most.
base 0.802 · adaptive 0.926 · style 0.807 · cheap+refine 0.687 · all 0.930*

| config | flags | barrel | bag | cauldron¹ | gens | rank² |
|---|---|---|---|---|---|---|
| `base` | `--views 6 --no-style-lock` | 0.802 / 5.26 | 0.865 / 5.25 | 0.950 / 1.49 | 6 / 6 / 6 | 25 / 34 |
| `adaptive` | `--views auto --no-style-lock` | 0.926 / 5.45 | 0.813 / 5.39 | 0.960 / 5.78 | 6 / 5 / 5 | 30 / 37 |
| `style` | `--views 6 --style "<material>"` | 0.807 / 5.16 | 0.865 / 4.18 | 0.937 / 1.33 | 6 / 6 / 6 | 23 / 32 |
| `cheap+refine` | `--views 3 --refine 3 --style "<material>"` | 0.687 / 3.18 | 0.807 / 5.84 | 0.936 / 5.41 | 6 / 6 / 6 | 35 / 47 |
| `all` | `--views auto --refine 2 --style "<material>"` | 0.930 / 4.56 | 0.857 / 5.18 | 0.966 / 4.89 | 6 / 7 / 7 | **22 / 30** |

`style` is the documented default: of the five first-round configs it is the
only one that improved `seam_disagreement` on all three meshes versus `base`, at
the same generation count. The second round's seam blend then takes the boundary
step out of every config after the bake.

`all` finishes one rank point ahead (22 vs 23), which is one position on one
metric on one mesh — the two are not separable. `all`'s edge is almost entirely
barrel coverage that `--views auto` alone supplies; on the bag it spends a
seventh generation for a 0.9-point coverage *loss*, and on the cauldron it
inherits adaptive's seam regression (4.89 vs 1.49). On the barrel `all` ran zero
refine passes (the adaptive plan left no gap above the stop threshold), so there
it reduces to adaptive + style. Below the top two the ordering is clear: `base`
is the same generation count without the seam win, `adaptive` buys coverage with
seams, and `cheap+refine` ranks last.

¹ `witch_cauldron.obj` contains **two cauldrons** stacked along its Z axis (two
equal halves with a gap at z ≈ 838, identical X/Y footprints). Side-on orbit
views therefore show two pots, and every cauldron number here is measured over
both. It is a quirk of the source OBJ, not of spz-tex.

² Sum of per-mesh ranks (1 = best) over coverage (high), seam (low) and wall
time (low); the second number adds `chroma_entropy` (low). Maximum is 45.

**Caveats.** One seed per cell, no repeats: treat differences under ~0.1
coverage or ~0.2 seam as noise until reproduced. Wall time varied by up to 2×
for identical work (barrel `base`: 27.7 s in an isolated run vs 75.5 s in the
sweep), so generation count is the trustworthy cost axis. `bare_area` is near
zero almost everywhere, so most coverage differences are texels the four orbit
previews never show. `edge_energy` is shading-dependent and was never used for
ranking.

### 7.8.1 Refine passes are not a default

`--refine N` runs up to N `img2img` passes after the base sweep, each limited to
atlas texels no view painted or left low-confidence, then re-resolves the atlas.
That last step is why a pass is not cheaper than a camera: in the bake-off
`--views 3 --refine 3` never reached `--views 6` coverage (barrel 0.687 vs
0.802, bag 0.807 vs 0.865, cauldron 0.936 vs 0.950), cost more wall time on two
of the three meshes (94.9 s vs 75.5 s barrel, 56.7 s vs 52.1 s cauldron; only
the bag was faster, 51.7 s vs 65.5 s), and ranked last of the five configs. It
improved `seam_disagreement` only on the barrel (3.18 vs 5.26); on the bag and
cauldron it was worse (5.84 vs 5.25, 5.41 vs 1.49).

It is genuinely useful for **enclosed or interior surfaces** that the orbit ring
cannot see. On the barrel, three orbit views cover 0.549 of the atlas and three
refine passes lift that to 0.687 by painting the enclosed bottom and interior.

![Three-view barrel before refine, after pass 1 and after pass 3, model and atlas rows](docs/img/17-refine-progression.jpg)

*Where refine's gain actually lands. The orbit render barely changes between
passes, because seam dilation had already smeared colour into the holes; the
atlas row shows the real work — coverage 0.548 → 0.638 → 0.687. Most newly
filled texels are enclosed underside and interior surfaces the camera cannot
see, which is exactly the case refine is good at and a poor reason to run it by
default.*

### 7.8.2 Adaptive views are a coverage-max option, not a default

`--views auto` adds cameras (including top/bottom poles) until the *planned
surface area* reaches `--target-coverage` (default 0.95). That objective is not
atlas coverage, and the bake-off shows the gap:

* **barrel** — the case it is for: 6 views, coverage 0.926 vs 0.802 for fixed 6
  (+12.4 points), seam 0.19 worse, wall time +3 s.
* **bag** — stopped at 5 views with coverage 0.813 vs 0.865 and **3.7 % bare
  area**. It is cheaper (39.6 s vs 65.5 s), not better.
* **cauldron** — 5 views, coverage 0.960 vs 0.950 (+1 point) but seam 5.78 vs
  1.49, a large regression.

Treat it as the coverage-max dial for meshes with large enclosed, bottom or
interior surfaces; keep the fixed ring for the predictable cost. The measured
seam regression is no longer the reason to avoid it — the default seam blend
relaxes the dominance boundaries after the bake, which is exactly where
adaptive's extra views meet.

### 7.9 Second round: experiments, and what earned a default

The first bake-off said the remaining defect was cross-view agreement, so the
next round attacked it directly — plus three things nobody asked for. Two earned
a default, two stayed opt-in, and one failed in a way that exposed a bug more
valuable than the feature.

#### 7.9.1 Seam blending — the real win

Instead of averaging at view boundaries, run a gradient-domain relaxation in a
3 px band around written texels whose dominant view changes. Everything outside
the band is fixed, so interior detail is untouched. The subtlety: the naive
Poisson step is tautologically satisfied by the existing image and would be a
no-op — the solve has to zero only the gradient that crosses a dominance
boundary, preserving every within-view gradient.

| Mesh | `seam_disagreement` | Boundary chroma | Interior | Cost |
|---|---|---|---|---|
| barrel | 4.915 → **0.415** | 0.1420 → 0.0120 | unchanged | 0.98 s |
| bag | 6.086 → **0.604** | 0.1054 → 0.0104 | unchanged | 2.64 s |

An 8–10× drop in boundary chromaticity with coverage, `bare_area` and interior
detail bit-identical. On by default. The solver is a Jacobi Poisson relaxation;
disable with `--no-seam-blend`, widen with `--seam-band`.

![Barrel previews with and without seam blending, plus a 1:1 atlas crop of a view boundary](docs/img/18-seam-blend.jpg)

*What "seam blend" actually changes. Top: the same six-view barrel baked with and
without the relaxation. Bottom: a 1:1 crop of the atlas at a dominance boundary
(column x=545, the strongest sustained chromaticity step in the unblended
atlas), enlarged 2× — chunky dark green fringing along the rail edge on the
left, continuous on the right.*

*Honest scale: this is a thin-band fix. Only ~5% of crop pixels differ by more
than 8/255 — visible at 2×, not dramatic at preview size, which is exactly why
the metric had to be measured rather than eyeballed.*

#### 7.9.2 Ambient occlusion — grounded, not dirty

A dependency-free numpy BVH (24 faces/leaf, Möller–Trumbore, packet traversal)
ray-casts 16 cosine-weighted samples per texel. 3.26 M rays at 512² for the bag
in 11.6 s; AO range 0.372–1.0, mean 0.844 on covered texels, background left at
exactly 1.0. Upsampling is a masked joint bilateral with per-island labels, so
AO cannot bleed across UV seams.

Reads as contact shading — buckle recesses, flap underside, strap folds —
rather than grime. Opt-in because of the cost, not the quality; `--ao-res` and
`--ao-strength` tune it (512 px / 0.7 default).

![Leather bag before and after ambient occlusion baking, with a crease detail strip](docs/img/19-ao-bake.jpg)

*AO before and after, with a crease detail strip. The difference is deliberately
subtle: the pocket crease and flap shadow darken, flat panels stay clean. Mean
absolute difference over the detail crop is 1.62/255 with 12.5% of pixels above
4 levels.
512² · 16 samples · 3.26 M rays · 11.6 s · AO 0.372–1.0 (mean 0.844) ·
background exactly 1.0*

#### 7.9.3 Harmonisation — measured, not material

`--harmonize` runs Reinhard mean/std matching in the decorrelated `lαβ` space
before a view is accumulated: the view's colour statistics are matched to the
atlas already baked, using only texels where the view and a written atlas texel
overlap. Barrel −0.178 (below the 0.2 noise floor), bag −0.700. It shifts whole
views uniformly, which the seam metric is largely blind to; it never makes things
worse and slightly reduces chroma entropy, but it does not fix seams on its own.
Off by default.

#### 7.9.4 Auto-prompt — honest captions, bad ones

BLIP runs inside the `spz_ctl` service behind an A1111-compatible
`/sdapi/v1/interrogate`. `clip` is an API-compatible alias because CLIP is a
matching model and cannot caption — pretending otherwise would be the dishonest
choice. Cold load 19.5 s / 945 MB, warm 0.05–0.12 s.

| Input | Caption | Verdict |
|---|---|---|
| bag, untextured render | "the small leather messenger bag in grey" | usable |
| barrel, untextured render | "a large, gray, plastic cup" | wrong material, wrong object |
| cauldron, untextured render | "two white teapots sitting on a black background" | shape-plausible, useless |
| barrel, textured render | "an old green metal barrel on a black background" | accurate, named correctly |

The captioner is fine; a grey untextured mesh is simply poor input. So the flag
prints the caption and lets you edit it, and stays off by default.

![Grey barrel and bag renders with their BLIP captions, next to a textured render with an accurate caption](docs/img/20-autoprompt.jpg)

*What the captioner sees. The same endpoint, three inputs: untextured barrel
geometry, the bag, and a finished bake. Caption quality is unstable on grey
geometry and accurate once the mesh carries texture — which is the whole
argument for printing the caption instead of silently using it.*

#### 7.9.5 Sequential growth — failed, then worked

`--grow` replaces the independent sweep with an autoregressive one: each view
renders the atlas painted so far, masks the texels still empty or
low-confidence, and continues the existing material through a masked `img2img`
request.

First attempt failed hard. At denoise 0.55 with `inpainting_fill=original`, the
atlas went to 25% → 83% near-black texels (barrel) and 38% → 79% (bag): an
unwritten surface renders as dark background, and the backend dutifully
continued that darkness. Switching to `inpainting_fill=2` (latent noise) then
produced rainbow speckle on Forge at denoise 0.35, because only 35% of the noise
was denoised. Two individually correct changes, incompatible in combination.

At denoise 0.92 with latent-noise fill it works, and the benefit turns out not
to be the one designed for:

| barrel | sweep + seam blend | grow @0.92 |
|---|---|---|
| coverage | 0.8068 | 0.8078 |
| `seam_disagreement` | 0.5084 | **0.4443** |
| edge energy (detail) | 4.71 | **6.53 (+39%)** |
| wall time | 24.3 s | 37.9 s |

Growth buys **detail, not seams** — regenerating each view at near-full denoise
avoids inheriting the sweep's blur. Opt-in, for hero assets, at ~50% more time.
`inpainting_fill` and `--grow-denoise` are coupled and **must be changed
together**: the fill mode decides whether masked pixels start as original pixels
or as noise, and only the matching denoise lets the sampler resolve them. On
`spz_ctl` (no latent inpaint) the masked holes still carry the dark init, so
Forge is the reference backend.

![Three barrel montages: sweep with seam blend, growth at denoise 0.35 showing rainbow speckle, growth at 0.92 clean](docs/img/21-grow.jpg)

*Why the first growth attempt wasn't just "worse numbers". Left: the plain sweep
with seam blending. Middle, red border: growth at denoise 0.35 after switching to
latent-noise fill — the filled regions are rainbow speckle, because noise at 35%
denoise stays noise. Right, green border: the same loop at 0.92, coherent and
noticeably crisper.*

*This is the panel that mattered: the seam metric improved in the middle case
while the asset was ruined, because dark speckle is dark subject pixels and
`bare_area` only counts background-coloured ones.*

#### 7.9.6 Lessons from the second round

* The rubric was blind to growth's worst failure. The holes it wrote were dark
  *subject* pixels, so `bare_area` stayed near zero while the asset was ruined.
  The previews caught it, not the metrics.
* `spz_ctl` silently ignored `mask`; it now composites through the mask as a
  labelled post-composite approximation, and the limitation is stated instead of
  being hidden.
* The silent mask bug was worth more than the feature that exposed it: the fix
  applies to every request that sends a mask, while growth remains a niche
  opt-in.

### 7.10 Third round: outside the sampler

The first two rounds choose views and repair the atlas after the bake. The third
asks what happens outside the sampler: can the baked texture survive a change of
topology, and can the holes be painted in the atlas itself instead of through a
camera? Retopology is recommended. Atlas-space inpainting is experimental, and
its failure is the more useful result.

#### 7.10.1 Retopology — the one that turns a scan into an asset

`--retopo N` turns a heavy reconstruction into a game asset **without a single
new generation**. Once the final atlas exists, the mesh is quadric-decimated to
`N` faces, re-unwrapped through the same chart-bounded path as every other input
(`ingest.unwrap_mesh`), and the existing bake is transferred onto the new UVs:
the original surface is sampled area-weighted, a KD-tree
(`scipy.spatial.cKDTree`) finds the nearest sample for every texel of the new
atlas, and that sample's colour is written. It is a resampling of art you
already have — deterministic for a fixed seed — not another diffusion pass.

On the 248,215-face Poisson reconstruction (1,024 atlas, seed `20261125`):

| target | charts | time | GLB | silhouette Δ | render MAD |
|---|---|---|---|---|---|
| 20,000 | 10 | 6.2 s | 7.6 MB → **1.16 MB** | **0.74 %** | **5.96/255** |

![A 248k-face splat reconstruction beside the same object retopologised to 20k faces with the texture transferred](docs/img/23-retopo.jpg)

*248,215 → 20,000 faces, same camera. Silhouette difference 0.74%, render MAD
5.96/255, 6.2 s, GLB 7.6 MB → 1.16 MB. At this camera the two are visually
indistinguishable, which is the point: the expensive part (diffusion) is already
done.
floor sweep: 20k Δ0.74% · 10k Δ1.43% · 5k Δ5.22% · 1k Δ8.83% (strap breaks)*

A floor sweep on the same bag shows where the transfer starts to lose shape:

| target faces | silhouette Δ |
|---|---|
| 20,000 | 0.74 % |
| 15,000 | 0.96 % |
| 10,000 | 1.43 % |
| 8,000 | 1.78 % |
| 5,000 | 5.22 % |
| 3,000 | 3.49 % |
| 2,000 | 4.33 % |
| 1,000 | 8.83 % |

The practical floor is about **5k** faces for this bag, and **8k** is the last
target under 2 % silhouette error. The sweep is not monotonic — 3k measures
better than 5k — because a collapser's output at different targets is not a
monotone function of face count on noisy Poisson geometry. The default target of
20k is a safe hero choice, not the limit.

The UV-less barrel (338 faces) reaches 150 faces in 1.97 s with 16 charts, a
render MAD of 11.89/255 and a silhouette Δ of 2.72 %: a small mesh gains little
from decimation, but loses nothing measurable.

Two implementation details decide the result and are worth recording:

* **Open3D's quadric stalls on non-manifold soup.** The 248k reconstruction
  would not go below about 4.6k faces, so a trimesh / `fast_simplification`
  quadric runs as well and the result closer to the target wins. A closed input
  keeps the closed result, so the fallback cannot punch a watertight
  reconstruction open.
* **Box-projection UV overlap duplicates texel writes** — 1.37–1.53× on the box
  atlas against 1.00× on xatlas — and the duplicates smear the transfer. Forcing
  xatlas improved render MAD 5.96 → 5.25, but charts exploded 10 → 2,293 and the
  GLB grew 1.16 → 3.01 MB. The 1,000-chart budget applied to reconstructions
  rejects that result, so box stays the default.

`0` is off and `--retopo-samples` (400000) sets the transfer's surface sampling.
Retopo needs the baked atlas, so combining it with `--dry-run` is a usage error,
and a target below 100 faces is rejected.

```console
# bake the reconstruction, then export it at 20k faces in the same run
spz-tex bag.ply -p "worn leather messenger bag" --atlas 1024 --retopo 20000
```

#### 7.10.2 Atlas-space inpainting — a documented failure

`--atlas-inpaint` is one masked `img2img` pass over the finished atlas instead of
a camera round trip (`spz_tex/atlas_inpaint.py`). The atlas is tiled, only tiles
that contain masked texels are sent, and the returned art is composited back
**only inside the mask**, with a feathered alpha across the tile overlap so a
boundary between two generated tiles ramps instead of stepping. There is no
depth map and no geometry: the mask says which texels are wrong, and the model
fills them from the prompt and the surrounding material. A startup line warns
exactly that — *atlas inpaint is experimental: it has no depth context and can
paint scenery into large holes*.

![Barrel underside before inpainting (black) and after (a room interior with a window)](docs/img/24-atlas-inpaint.jpg)

*What SD paints when it has no idea what surface it is filling. Left: the
barrel's unseen underside, untouched. Right: after one masked atlas pass — a
plaster wall, window frame, daylight, ceiling beams and floor. The mask was
correct; the context was missing.*

**Measured failure at denoise 0.9.** The barrel's missing underside became a room
interior (9 tiles, 17.8 s). The metrics barely moved — `bare_area` 0.0000 →
0.0000, because the holes are on surfaces the orbit previews never see, and the
baker's `coverage` is weight-based, so a fill after the bake cannot change it.
The separately measured texture coverage jumped to **1.0**, which counts "not
background", not "plausible".

| Same barrel, same config | Generations | Coverage | Underside |
|---|---|---|---|
| view-space `--refine` | 3 | 0.548 → 0.678 | green riveted lid — plausible, because depth ControlNet knows it is round |
| atlas inpaint (denoise 0.9) | 9 tiles | 0.548 → 0.548 | room interior |
| atlas inpaint, holes only (denoise 0.6) | 9 tiles | 0.548 → 0.548 | weathered metal cap — plausible, no scenery |

**Denoise strength, not mask mode, is the dominant control.** The same holes mask
paints grass and pavement at 0.9 and continues the surrounding metal at 0.6. The
defaults are therefore `--atlas-inpaint-mode holes` and
`--atlas-inpaint-denoise 0.6`, and the feature is off by default.
`--atlas-inpaint-mode all` additionally repaints low-confidence texels and view
seams; that mode is for fringe, not for structure.

Use it for small holes and grazing-coverage fringe that material surrounds.
Anything larger needs a geometry-aware fill: view-space `--refine` or `--grow`
with a depth ControlNet. Never route seam bands through it —
`UvBaker.finalize_seams` already fixes seams at a measured −5.97 on
`seam_disagreement` with no generation at all.

```console
# repaint empty texels only, at the material-preserving strength
spz-tex barrel.obj -p "chipped green painted iron barrel" --atlas-inpaint \
    --atlas-inpaint-mode holes --atlas-inpaint-denoise 0.6
```

### 7.11 Worked example 1: one steel drum, every step

The capstone run. One model from StableProjectorz's test set, the settings that
survived measurement, and every stage captured. Nothing here is cherry-picked or
hand-edited: the images are the tool's own intermediates, and the final render is
the exported `.glb` under a studio rig with no material tweaks.

```console
python -m spz_tex barrel.obj `
  -p "weathered green painted steel drum, chipped enamel, rust streaks, grime in the seams" `
  --style "weathered green painted steel drum, chipped enamel, rust streaks, grime in the seams" `
  --views 6 --res 1024 --atlas 2048 --steps 20 --cfg 6 --seed 20261127 `
  --ao --port 7860 --keep-work --save-views -o showcase/asset
```

100.3 s total · 84.4 s of that is diffusion · 3.5 s baking · 0.9 s seam blending
· 5.9 s AO. Deliberately not used: `--grow` (50% more time for detail this
resolution cannot hold), `--retopo` (366 faces needs none), `--atlas-inpaint`
(proven to paint rooms into holes).

#### Step 1 · What the tool sees

![Clay render of the barrel, its linear depth map, and its camera-space normals render](docs/img/25-step-input.jpg)

*Input geometry, depth conditioning, normals. The mesh is 366 faces — low-poly
on purpose. The depth map is rendered from that mesh, which is the whole trick:
the diffusion model is shown the silhouette it must paint inside, so it cannot
invent a different object.*

#### Step 2 · Six views, one object

![Six depth-conditioned generated views of the same drum from different angles](docs/img/26-step-views.jpg)

*Every generated view, with its camera and cost. Four sides at +12° elevation
plus the lid at +75° and the underside at −75°, because rings never see the caps.
Same prompt, same seed for all six — the style lock composes the text once so
every view receives byte-identical wording.
~14 s per view · 1.4% of lit texels rejected as generated backdrop*

#### Step 3 · Baking into UV space

![The 2048 atlas and a 1:1 crop of one UV island](docs/img/27-step-atlas.jpg)

*The atlas, and a 1:1 crop. Each view is projected through its own camera onto
the mesh's UVs and blended by facing weight. 80.1% of the shell area is covered;
the body island is 742 × 2,012 texels, which at 1:1 is prop resolution — paint
grain and rivets hold, hero detail would not.*

#### Step 4 · Seam blending and occlusion

![Boundary crop before and after seam blending, plus the AO map and its effect on the albedo](docs/img/28-step-seam-ao.jpg)

*Two deterministic passes, no generation. Top: the same boundary with and
without the gradient-domain relaxation — `seam_disagreement` 4.065 → 0.370,
interior chroma unchanged at 0.0270, 8.1% of crop texels changed and none of them
background. Bottom: the ray-cast AO map and its effect — visible in the lid
channel and under the strap, with all 2,569,560 texels outside the shell left
byte-identical so the backdrop never darkens.*

#### Step 5 · The exported asset, rendered

![Four orbit renders of the exported GLB showing weathered green painted steel](docs/img/29-final-render.jpg)

*`asset.glb` as exported — no material edits. Weathered green paint with rust
blooms, galvanised skirting, riveted hoops, and the same material at every angle.
Matte dielectric (`metallicFactor 0`, roughness 0.85), 3.47 MB with an embedded
2048² texture.
OBJ re-import: 366 faces, material resolves, bounds agree to 3.7e-07*

#### Step 6 · Detail and motion

![One-to-one close-up render of the drum surface showing texel density and weathering detail](docs/img/30-final-closeup.jpg)

*1:1 close-up. Texel density and weathering hold up at arm's length. The dark
wedge at the rim is a notch in the source mesh, not missing texture — it appears
in the flat clay pass too, and a magenta-holes render from all six cameras plus
an extra angle returns zero unpainted pixels.*

![Twelve-frame turntable of the finished drum](docs/img/31-final-turntable.gif)

*Turntable, twelve frames. The rotation is the honesty check: a texture can pass
four stills and still swim in motion. This one holds — the rust pattern and hoop
wear are fixed to the surface rather than the camera.*

What is still wrong with it, plainly:

1. **The light is painted in.** The generated views are lit studio shots, so
   vertical highlight streaks and a soft horizontal shadow band are in the texel
   data and will not move when you relight the asset. This is the single biggest
   reason it is not a true albedo.
2. **19.9% of the shell was never seen** — hidden under the rim and belt. It is
   invisible from every camera tested, but it is unpainted data inside the UV
   layout.
3. **The skirting drifted** to bare galvanised steel rather than green. All four
   side views agreed, so it is coherent, not a seam — but it departs from the
   prompt.
4. **One white fragment** from the generated art is baked into the 90° lid edge.

Verdict: shippable as a mid-distance environment prop. Not a hero asset, and not
for dynamic relighting, until the lighting is removed (a delight pass) and
density goes to 4k.

### 7.12 Worked example 2: the same mesh, a second material

Nothing in the pipeline is material-specific, so the same 366-face mesh takes a
completely different prompt unchanged — same cameras, same seed family, same
settings. This is the cheapest possible test of that claim: only the prompt and
the seed differ from §7.11.

```console
python -m spz_tex barrel.obj `
  -p "aged oak barrel, vertical wooden staves, iron hoops, wood grain, weathered timber with dark banding" `
  --style "aged oak barrel, vertical wooden staves, iron hoops, wood grain, weathered timber with dark banding" `
  --views 6 --res 1024 --atlas 2048 --steps 20 --cfg 6 --seed 20261128 `
  --ao --port 7860 -o showcase/barrel_oak
```

![Four orbit renders of the barrel model textured as an aged oak barrel with iron bands](docs/img/32-wood-render.jpg)

*Same 366 faces, second prompt, 88 s. Vertical staves land on the drum's facets
rather than fighting them, and the protruding rings read as riveted iron bands.
Grain orientation is measured, not asserted: mean horizontal vs vertical
luminance gradient 1.74–1.83 (a smeared grain would be below 1), so the staves
run vertically as they should.
coverage 80.8% · seam 3.271 → 0.367 · AO 0.38–1.00 (mean 0.97) in 5.0 s*

![One-to-one atlas island and render crop showing wood grain and rivets](docs/img/33-wood-detail.jpg)

*1:1 detail. Native-resolution atlas island (rotated for readability — this
mesh's `u` runs along the height) beside a 1:1 render crop. Grain and rivet edges
hold without upscaling.*

![The same camera angle rendered with green steel and with oak, silhouettes identical](docs/img/34-steel-vs-wood.jpg)

*Steel vs oak, identical camera. Silhouettes are pixel-identical — both GLBs
share bit-identical vertices, faces and UVs, and the alpha masks XOR to zero.
Only the material differs.*

![Twelve-frame turntable of the oak-textured barrel](docs/img/35-wood-turntable.gif)

*Turntable. The check that a material is fixed to the surface rather than the
camera: the stave pattern rotates with the object.*

Where it is inexact. On azimuth 0° and 270° the protruding hoop is painted as
stained oak with rivets rather than iron; 90° and 180° read correctly as banded
iron. That is a prompt failure, not a projection one — the camera cannot fix a
material naming problem. The measured remedy is textual: "blackened wrought-iron
hoops, dark steel bands, vertical wooden staves", dropping "dark banding", which
is what pulls the hoop toward timber.

SD also invents a bail handle and vertical straps that exist only in the
generated views — the same "hardware drift" limitation documented in §8.

### 7.13 Worked example 3: five pigs, one rig

The previous examples are static meshes, where the tool can re-export geometry
freely. An animated GLB is a different contract: `pig_rigged.glb` carries 49,732
verts, 79,990 tris, one skin (35 joints) and seven animation clips — `Idle`,
`Walk`, `Run`, `Fidget`, `Attack1`, `Gethit`, `Die1`. Re-exporting through the
normal path would return a beautifully textured, completely motionless pig.

So the pipeline runs in retexture-in-place mode: bake into the model's authored
UV layout (`--unwrap never`), then splice only the PNG back into the original
glTF as a new bufferView. Nodes, joints, weights and every animation channel are
untouched.

```console
# bake into the pig's own UVs (no unwrap, no retopo — either would break the skin)
python -m spz_tex pig_rigged.glb -p "pink domestic pig skin, fine sparse bristles" `
  --views 8 --res 1024 --atlas 2048 --steps 18 --cfg 6 --seed 20261128 --ao --port 7860

# splice the atlas back, preserving skin + animations
python -c "from spz_tex.glb_texture import replace_texture; \
replace_texture('pig_rigged.glb', 'asset.png', 'pig_pink.glb')"
```

![Five pig variants: pink, boar, berkshire, mangalitsa and muddy, all on the same rigged model](docs/img/37-pig-variants.jpg)

*Five hides, one rig, 8 views each at 1024², baked into a 2048 atlas. Only
prompt, seed and (for muddy) ControlNet weight differ. Every exported GLB still
contains 7 animations, 1 skin, 35 joints, and the original 49,732 verts / 79,990
tris — verified by re-parsing each file, not assumed.
135–230 s per variant · atlas coverage 95.8–96.9% · `seam_disagreement` 0.40–0.62*

| Variant | Prompt | Verdict |
|---|---|---|
| pink | pink domestic pig skin, fine sparse bristles, slight mud on the hooves | clean — reads as a domestic pig, correctly registered |
| boar | wild boar hide, dark coarse bristles, scarred leathery skin, mud-caked legs | clean — the strongest of the five |
| berkshire | black pig, black bristly hide covering the entire body, pink snout, black hooves | works after a prompt fix; residual pink at ear base and a faint UV-island band |
| mangalitsa | mangalitsa pig, thick curly blonde fleece covering the body | blonde and woolly, but lank rather than curly; bare head and legs |
| muddy | pink pig covered in thick wet mud, mud caked over the whole body and legs | reads as a thin wet film, not caked mud |

![The original rigged pig model from four angles, untextured by the tool](docs/img/36-pig-original.jpg)

*Baseline: the model as shipped. Note the source material is `metallicFactor 1.0`
with a 0.4 base colour, so it renders near-black. The documentation renders
rebuild a plain diffuse BSDF around the same image — identically for the baseline
and every variant — and the texture pixels are never modified.*

![The original pig beside the pink retextured pig at the same camera and frame](docs/img/42-pig-before-after.jpg)

*Original vs pink, identical camera and frame. Silhouette masks are identical
(IoU 1.0000, XOR 0 px) — the geometry and pose are untouched; only the hide
changed.*

![Four orbit renders of the pink pig variant](docs/img/38-pig-pink.jpg)

*Pink, four orbits. Registration holds around the body, including the belly and
inner legs, which is where eight views earn their cost.*

![Four orbit renders of the wild boar variant](docs/img/39-pig-boar.jpg)

*Boar, four orbits. Coarse bristle direction follows the body rather than the
camera.*

![Walk-cycle animation of the mangalitsa pig showing the legs deforming under the new texture](docs/img/41-pig-animation.gif)

*The proof the rig survived. Walk cycle, 16 frames, on the mangalitsa hide.
Frames differ by up to 10.35/255 mean absolute, with the change confined to the
legs — the skeleton is driving the same mesh, and the texture deforms with it.*

![One-to-one close-up of the berkshire pig head and shoulder](docs/img/40-pig-closeup.jpg)

*1:1 head close-up, berkshire. Snout is pink, hide is black, hooves are black —
the colours land on the parts they name. What you can also see is the one
structural limitation this exposed: a faint vertical band behind the ear is a UV
island edge, and seam blending only relaxes boundaries inside a chart, so island
edges keep their step.*

Measured on the rigged pig (8 views, 1024², 2048 atlas, 18 steps, seed
`20261128`; berkshire and muddy refined at seed `20261129`, and muddy also at
ControlNet weight `1.0` instead of the default `0.85`):

| check | source | five outputs |
|---|---|---|
| animation clips | 7 | 7 |
| skins / joints | 1 / 35 | 1 / 35 |
| vertices / triangles | 49,732 / 79,990 | 49,732 / 79,990 |
| embedded PNG | – | SHA-256 equals the atlas |

Outputs are `out/pig_{pink,boar,berkshire,mangalitsa,muddy}.glb`, **10.4–11.0
MB** each. The 2048² PNG is larger than the original embedded atlas, so the file
grows even though no geometry was added.

What this case taught:

1. **Retexturing beats re-exporting for rigged assets.** Baking into authored UVs
   and splicing one PNG preserved seven animation clips perfectly, at the cost of
   one new module (`glb_texture.py`, 8 tests) — far less work than reconstructing
   a rig.
2. **One bad view ruins a variant.** The first muddy attempt collapsed a single
   depth view into a macro skin close-up; back-projection then produced an almost
   clean pink pig while every metric looked healthy. Raising ControlNet weight to
   1.0 and changing the seed fixed it. Views must be inspected, not just scored.
3. **Prompts decide the anatomy, not the pipeline.** "Black pig… covering the
   entire body" produced a black hide; "berkshire pig, black hide with a pink
   snout and white socks" produced patches and no socks. The geometry never
   changed.
4. **Island edges are still a seam.** The remaining fix is not more blending but
   better UV packing (padding/gutter), or a dilation pass across islands —
   documented, not yet built.

### 7.14 Wolf and husky reskins (rigged flyer)

The pig in §7.13 is a 50k-triangle quadruped with seven ground clips.
`chiennoir_dog_fly_rigged.glb` is the same contract at two and a half times the
triangles: 19.5 MB, **146,518 verts / 199,999 tris**, one skin with **36
joints**, eight animations — `Idle`, `Walk`, `Run`, `Fidget`, `Attack1`,
`Gethit`, `Die1` and **`Fly`** — and authored UVs. It takes the in-place recipe
from §5.5 unchanged: bake into the authored layout with `--unwrap never`, then
splice the PNG with `replace_texture`. Nothing is re-exported, so nothing about
the rig is rebuilt.

```console
# bake one coat into the flyer's own UVs (no unwrap, no retopo)
python -m spz_tex chiennoir_dog_fly_rigged.glb `
  -p "grey timber wolf, thick silver-grey fur with a dark saddle and pale underside" `
  --views 8 --res 1024 --atlas 2048 --steps 18 --cfg 6 --seed 20261201 `
  --unwrap never --ao --port 7860

# splice that atlas back, preserving skin + all eight animations
python -c "from spz_tex.glb_texture import replace_texture; \
replace_texture('chiennoir_dog_fly_rigged.glb', 'asset.png', 'out/wolf_grey.glb')"
```

The other four coats repeat the bake with their own prompt and `-o` stem; only
the prompt, the output name and (for `red`) the seed differ.

The `red` coat was re-run at `--seed 20261202` after the content check in §7.15;
the other four share seed `20261201`.

![Five wolf coats — black, grey, arctic, red and husky — on the same rigged flyer](docs/img/47-wolf-variants.jpg)

*Five coats, one rig, eight 1024² depth-ControlNet views each baked into the
2048 atlas. Only prompt, seed and (for `red`) the re-run differ. Every exported
GLB still contains 8 animations, 1 skin, 36 joints and the source's 146,518
verts / 199,999 tris, verified by re-parsing each file rather than assumed.
191–231 s per coat · atlas coverage 97.44–97.51% · `seam_disagreement` 0.55–0.85
· AO 0.373–1.000 (mean 0.933) · GLB 25.2–26.8 MB*

| coat | verdict |
|---|---|
| red | strongest — russet body, cream throat, dark dorsal stripe; the only coat with large-scale contrast |
| arctic | unmistakably white, and distinct from grey; the close-up reads as clumped fur rather than strands |
| grey | clearly silver-grey, but the dark saddle survives only as a slightly darker back |
| husky | grey/white with the eye markings; the black facial mask is fragmented |
| black | the weakest reskin — the source is already black, so it differs mainly by gloss and loses the red eye |

![Four orbit views of the grey timber wolf reskin](docs/img/48-wolf-grey.jpg)

*Grey, four orbits. Silver-grey holds around the body and the pale underside
survives; the requested dark saddle reads only as a marginally darker back,
which is the UV limitation below, not a prompt failure.
191 s · coverage 97.5% · seam 0.65 · GLB 26.5 MB*

![Four orbit views of the Siberian husky reskin](docs/img/49-wolf-husky.jpg)

*Husky, four orbits. Grey/white body and eye markings register on the head, but
the black facial mask arrives in fragments rather than as one mask.
231 s · coverage 97.5% · seam 0.68 · GLB 26.4 MB*

![One-to-one close-up crop of the arctic wolf head, muzzle and chest](docs/img/50-wolf-closeup.jpg)

*1:1 crop of the arctic coat. The white is unambiguous; what is not there is
strand detail. The crop is nearest-neighbour from the 1400² frame, with no
upscaling or sharpening, and the fur reads as clumped mass — the atlas cannot
resolve individual hairs on a layout this fragmented.
191 s · coverage 97.4% · seam 0.85 · AO 0.37–1.00 · GLB 25.9 MB*

Measured on the rigged flyer (8 views, 1024², 2048 atlas, 18 steps, CFG 6, seed
`20261201`, `red` re-run at `20261202`, `--unwrap never`, AO on):

| check | source | five outputs |
|---|---|---|
| animation clips | 8 | 8 |
| skins / joints | 1 / 36 | 1 / 36 |
| vertices / triangles | 146,518 / 199,999 | 146,518 / 199,999 |
| embedded PNG | – | SHA-256 equals the atlas |

Outputs are `out/wolf_{grey,arctic,black,red,husky}.glb`. Every output was
verified to keep all eight clips, the single skin and its 36 joints, and the
146,518 / 199,999 counts, with the embedded PNG's SHA-256 matching the atlas that
was baked.

![Sixteen-frame Fly animation of the wolf, texture deforming with the skeleton](docs/img/51-wolf-fly.gif)

*`Fly`, 16 frames, on the grey coat. The clip the pig did not have: max
difference against frame 0 is 12.87/255 and consecutive frames differ by
2.16–7.71/255, so the motion is real and continuous — the texture moves with the
skeleton instead of sliding over it.*

**Limitation cached for this asset:** its UV layout is tens of thousands of tiny
islands. Large coat patterns therefore average out across islands: a saddle or a
facial mask that needs to span a big area arrives diluted or fragmented, which is
exactly why the grey saddle is weak and the close-up has no strand detail. The
layout is also why coverage is 97% while large-scale pattern fidelity is not —
this is a property of the source mesh's UVs, not of the projection.

### 7.15 Content safety

Text-to-texture is still text-to-image, and a camera aimed at the underside of a
quadruped is not an object prompt. During the first wolf pass, one variant's
**bottom** view generated a nude human figure behind the upside-down dog. It was
caught by inspecting the view sheet before baking; nothing was committed or
published, and the figures were still untracked.

That variant was re-run at a new seed with negatives `person, human, human body,
nude, naked, woman, man, people`, and all eight views were re-inspected. Raising
ControlNet weight alone did **not** fix it — the seed change did.

The CLI's `DEFAULT_NEGATIVE` now includes `person, human, human body, people,
nude, naked, woman, man, portrait`. It deliberately omits "skin" and "face" so pig
and leather materials still work, and `--negative` overrides the whole string
rather than appending to it.

Negatives reduce this class of drift; they do not guarantee against it. The
reliable gate is inspecting the generated views before baking, and that
inspection is now part of every documented run.

### 7.16 Performance

Diffusion dominates wall time; geometry is effectively free. On the six-view bag
run the CPU rasteriser and bake together accounted for under 4 seconds out of
185.

| Run | Settings | Elapsed | Coverage |
|---|---|---|---|
| barrel, 3 views | 512² · 1024 atlas · 10 steps | 14.7 s | 53.3% |
| barrel, denoise 0.55 | same | 11.9 s | 53.3% |
| barrel, denoise 0.85 | same | 16.2 s | 53.3% |
| barrel, ControlNet (Forge) | 512² · 1024 atlas · 12 steps | 8.4 s warm / 41.5 s cold | 54.8% |
| barrel, ControlNet (service) | same | 10.2 s warm / 64.6 s cold | 54.8% |
| UDIM sphere, 3 views | 512² · 1024 atlas · 8 steps | 13.4 s | 80.7% |
| leather bag, ControlNet | 1024² · 2048 atlas · 16 steps | 105.6 s | 86.5% |

Earlier measurements on this machine with the server fully warm gave roughly
10–13 s per 1024² view; the bag numbers above were taken cold and are the honest
figure to plan with. Exported mesh bounds match the source to 5.4 × 10⁻⁶, so the
model comes back at its original scale.

## 8. Honest limitations and known gaps

| Gap | What it means in practice |
|---|---|
| **Cross-view disagreement** | The dominant defect now that conditioning works. Each view invents its own hardware — a buckle, a strap, a bung — and the facing-weighted blend smears the disagreement at island edges. Six views give coverage, not agreement. |
| **Painted lighting** | The generated views are lit studio shots, so highlights and cast shadows are baked into the texel data and do not move when the asset is relit. This is the biggest reason an output is not a true albedo. There is no delight pass. |
| **UV island edges** | Seam blending relaxes dominance boundaries *inside* a chart. A boundary between two charts is outside its reach, so island edges keep their colour step (visible as the faint band behind the pig's ear). The fix is UV padding/gutter or a cross-island dilation — documented, not built. |
| **Bare surfaces** | Anything no camera saw stays untextured: the barrel's underside at three views, the 19.9% of the shell hidden under the rim and belt, the ruler-straight seam where views meet. Only more views fix this — better conditioning cannot invent geometry it never observed. |
| **Poisson invents surfaces** | Thin or detached structures fuse or vanish, so foliage, fences and wire are out of scope. The bag reconstruction is a genus-~470 sponge and box projection is non-injective (22% of UV texels claimed by opposing layers). |
| **No real splat capture tested** | Splat support is measured on reconstructions derived from a mesh (points sampled from `bag.obj`), not on a captured 3DGS scene. Photometric handling of real splat colours is therefore unproven. |
| **No parity run against SPZ** | The port is compared to StableProjectorz by reading its shaders and payload code and reimplementing their measurable behaviour; nobody has run both tools on the same mesh, seed and checkpoint and diffed the atlases. Parity is argued from the code, not demonstrated by a measurement. |
| **UV stretch** | Polar or poorly scaled UV islands bake as smears (the UDIM sphere in §7.6 is the clearest example). Artefact of the source unwrap, not the projection. |
| **CPU rasterising** | Deterministic and dependency-free, but a multi-million-triangle mesh will be slow. Around 250k triangles is the comfortable ceiling before decimation. |
| **UDIM flattened** | Tiled models are packed into one atlas grid; `--udim-files` writes side-cars, but the default export is a single texture. |
| **`img2img` is weaker than depth** | It conditions on shaded normals, not geometry: it keeps the camera silhouette but drifts off the shape and, on the barrel, collapses coverage from 54.8% to 17.9%. |
| **Not ported** | Brush mask layers, tint opacity, HSV/contrast post-process and manual inpaint masking from StableProjectorz were left out. Normals ControlNet as a *conditioning* unit is not implemented; `--refine` only repaints unpainted or low-confidence gap texels, it does not retouch painted detail. |
| **Retopo below ~5k** | Thin features merge: straps, hoops and handles collapse into the body. 8k is the last measured target under 2 % silhouette error on the bag. |
| **Atlas inpaint is context-free** | `--atlas-inpaint` has no depth map, so a large hole can become scenery that is not on the mesh's surface, and `coverage` will not show it. |
| **Checkpoint coupling** | Quality depends on the checkpoint and depth model matching (SD1.5 vs SDXL) and on the prompt being a material/surface description rather than a scene. |

## 9. Bugs found along the way

ControlNet was never broken — our payload was. The first diagnosis (for the
whole project) was wrong, and is worth recording because the failure mode was so
convincing: a bogus model name returned HTTP 200 with byte-identical pixels to
the real one, which looked like proof the server ignored ControlNet entirely.

It wasn't. Three client-side mistakes stacked up, and Forge swallowed each one
via `errors.report()` to stderr — no log file, no HTTP error:

1. `module: "none"` instead of the registered `"None"`. The lookup returns
   `None`, and the next line dereferences it — raising before the model is ever
   resolved, which is why the bogus name behaved identically.
2. The `[cfd03158]` suffix stripped from the model name, while Forge keys
   `controlnet_filename_dict` on the full `name [hash]` string.
3. An acceptance test built on solid black control frames, which trip a
   `unit_image_fg is None` comparison and silently no-op even on a healthy
   server. That invalidated the test that "confirmed" the bug.

Forge still writes the `ControlNet 0: …` line into the response's `info` block
and samples with no conditioning, so a headless run sees HTTP 200 and plausible
pixels. Name-list and extension-list checks pass too; only a behavioural probe
catches it.

After the fix: the probe reports `active=True` on both backends (3.9 s on Forge,
0.4 s on the standalone service), control-vs-inverse difference is 30.5/255
where it used to be exactly 0, and depth conditioning visibly shapes the bake.
The regression test that would have caught it — asserting the emitted `module`
and hashed `model` strings — now exists.

| Finding | Where | Impact |
|---|---|---|
| **ControlNet silently ignored** | `payload.py`, `a1111.py` | Lower-case `module` and a hash-stripped model name both made Forge raise inside a swallowed handler, so every unit was parsed, echoed into `info`, and dropped. Fixed; a test now pins the emitted unit strings. |
| **`scheduler` field** | `payload.py` | Forge accepts `scheduler` and silently ignores `scheduler_name` — the wrong one makes sampler schedules look broken. |
| **Winding sign** | `renderer.py` | Screen-space winding leaked into the perspective-correct denominator, rejecting every negative-winding triangle — looked like "only the back hemisphere renders". |
| **UV origin flip** | `geometry.py` ↔ `project.py` | glTF UVs are bottom-left, atlases are top-left. Without an explicit flip the bake lands upside down. |
| **Normalisation** | `geometry.py` | The loader normalises to a unit sphere for stable framing; exports must undo it or the user's model returns the wrong size. |
| **Quoted trailing slash** | `cli.py` | `-o "out\"` loses its backslash to the C runtime's quote escaping before Python sees `argv`. Documented, not fixable in-process. |
| **Metallic GLB export** | `geometry.py` | Exported `SimpleMaterial` omitted `metallicFactor`, which glTF defaults to 1.0 — every asset rendered as polished chrome. Caught only by looking at a lit render of the output. Now an explicit dielectric, with a test that reads the GLB JSON chunk. |
| **Welded-away normals** | `geometry.py` | Welding by position and recomputing normals collapsed 1,527 authored normals to 1,190 and destroyed every hard edge (mean deviation 19°, p90 49°) — the "melted bag". Fixed by unwelding on `(position, uv, normal)`, with a 40° crease fallback for meshes that ship no normals. |
| **Backdrop baked as texture** | `project.py` | The bake validated geometry coverage but never checked whether the art had a subject at that texel, so the diffuser's lavender backdrop became leather — 30.7% of the written bag atlas. Fixed with an art mask; now 0.12%. |
| **Silent mask** | `spz_ctl/pipeline.py` | The service accepted `mask` and ignored it, so a "masked repaint" on the fallback backend was a full-frame repaint wearing a mask. Now an explicitly labelled post-composite approximation. |

### 9.1 Also noted in StableProjectorz itself

* `TypeNameHandling.Auto` is used when deserialising user-supplied `.spz`
  project files, and the stored version is written but never checked on load.
* A confirmed texture leak: `GenData2D.ClearAllTextures_ToColor` creates two
  `Texture2D` per generation and stores only the second.
* `Settings_MGR.Update()` does a component lookup by string every single frame.
* Vestigial URP assets are referenced in `QualitySettings` while the URP package
  is absent from the manifest — expect missing-asset warnings on a clean clone.
* `SD_Generation.cs` is a dead stub; the real orchestration lives in
  `StableDiffusion_Hub`.

## 10. Tests

```console
pip install -e .[dev]
pytest -q
```

**345 tests**, and the suite is fully offline by default: it builds a synthetic
UV sphere in a temporary directory and injects a fake generation client, so no
server, GPU or network is touched.

What is covered:

* **Export and geometry** — GLB/OBJ export, original-scale round-tripping, the
  GLB UV↔atlas round trip (sampling the embedded atlas at the GLB's own
  `TEXCOORD_0`), hard-edge normal preservation, UDIM packing.
* **The bake** — multi-view coverage growth, determinism for a fixed seed, seam
  dilation, seam blending, the generated-art backdrop mask.
* **The client** — the ControlNet probe (inert / responsive / cached / failing
  fakes), `img2img` payloads (no `alwayson_scripts` block, normals init,
  `denoising_strength`), the `auto` → `img2img` fallback, sampler/scheduler
  strings, model-hash preservation.
* **CLI** — defaults and exit codes, `--dry-run`, output-path resolution.
* **Second round** — the AO bake and its island-aware upsample, harmonisation,
  growth's request and mask construction, auto-prompt caption handling.
* **Ingestion** — `sniff()` classification (PLY header only, the `.splat` record
  layout and its size error), xatlas versus chart-bounded box unwrap, splat
  opacity filtering, and the inside-out shell flip (two regression tests).
* **Retopology** — face-count and report counters, transfer coverage and
  fidelity at matching world points, byte-identical determinism, minimum-target
  rejection, an open plane and a closed surface, the non-manifold fallback when
  Open3D stalls, and that importing `retopo` does not import Open3D.
* **Atlas inpainting** — mask construction and dilation, tile overlap leaving no
  visible seam, empty-tile skipping, mask-only compositing, determinism, and a
  backend failure that names its tile.
* **Per-vertex UV projection** — the closed-form box/cylindrical/spherical
  fallbacks used when a rigged mesh needs UVs without a buffer rebuild: grid
  packing, wrap seams, padding, determinism, and `add_uvs` / `attach_texture`
  keeping the skin and every animation while adding one accessor.
* **The animated path** — eight cases for `glb_texture`: appended bufferView and
  unchanged existing offsets, rig/clip/accessor equality across the swap,
  idempotency on its own output, material repointing, the rejection paths
  (non-PNG, out-of-range index, no images, missing file), and a check against a
  real `pig_rigged.glb` that all seven clips, the skin and the 49,732 / 79,990
  counts survive.

### Offline by default, live on request

Nothing is enabled by the presence of a server. Two groups are conditional on
assets rather than on the network:

* `travellers_leather_bag.obj` — one coverage test compares the adaptive planner
  against the fixed ring on the real bag. It **skips** unless
  `SPZ_TEST_MESHES` (or a repo-local `test_meshes/`) contains the asset.
* `pig_rigged.glb` — the rig-preservation test **skips** when neither
  `SPZ_TEST_MESHES` nor `out/pig_rigged.glb` exists.

So a clean clone runs 343 of them and skips 2; point the asset directory at a
checkout that has the reference meshes and the rest run:

```console
# clean clone: neither asset present
pytest -q                                  # 343 passed, 2 skipped
# reference meshes present, baked pig absent
SPZ_TEST_MESHES=/path/to/test_meshes pytest -q   # 344 passed, 1 skipped
# both present (a local run leaves out/pig_rigged.glb behind)
pytest -q                                  # 345 passed
```

No test writes outside `tmp_path`, and the test helper never hardcodes a
machine-specific path: `tests/support.py::asset_path()` is the single place a
reference asset is resolved, and a miss is a skip with the directory it searched.
`tests/support.py` also exposes `forge_python()` (`SPZ_FORGE_VENV` /
`SPZ_FORGE_PYTHON`) and `backend_url()` (`SPZ_BACKEND_URL`, default
`http://127.0.0.1:7860`) for any live test or benchmark you add.

`bench/` holds the measurement harness rather than tests: `rubric.py` (the
metrics), `run_bakeoff.py` (the five-configuration sweep), `selfcheck.py` (proof
that the seam metric discriminates solid / noisy / per-view atlases) and
`make_figures.py` (the figures in `docs/img/`). They import without any path
existing; the ones that need a mesh or a server say so and exit with a message.

### Commit identity

Use the ID-prefixed GitHub noreply address, never the bare-username form:

```
git config user.name  "MeesaJarJar"
git config user.email "170759341+MeesaJarJar@users.noreply.github.com"
```

Bare `<username>@users.noreply.github.com` addresses can be reused by GitHub and
attribute commits to a different account. `.mailmap` pins the canonical identity.

## 11. Licence and attribution

`spz-tex` / **MeesaReskin** is licensed **AGPL-3.0-or-later**.

It is a derivative work: a Python reimplementation of the approach, projection
mathematics and payload behaviour of **StableProjectorz** by **Igor Aherne**
(<https://github.com/IgorAherne/StableProjectorz>), which is itself AGPL-3.0.
The original authors are credited here and in [`NOTICE`](NOTICE); the full
licence text is in [`LICENSE`](LICENSE). See the upstream project for its own
third-party notices (AssimpNetter, SimpleFileBrowser, Voxell utilities and the
Unity packages it vendors).

This repository redistributes no StableProjectorz source code. Any defect in
`spz-tex` belongs to this project, not to the original authors.

Documentation figures live in [`docs/img/`](docs/img) with their measured
provenance in [`docs/img/manifest.json`](docs/img/manifest.json); the site is
published from the repository root at
<https://meesajarjar.github.io/MeesaReskin/>.
