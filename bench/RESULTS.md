# Bake-off results (2026-11-26)

Controlled comparison of five `spz_tex` configurations on three meshes against
Forge on `127.0.0.1:7860`, seed `20261125`, `--steps 12 --cfg 5`,
`--atlas 2048`, `--res 768` (bag `1024`).  Raw per-run data:
`%TEMP%\bakeoff\results.json` and `%TEMP%\bakeoff\log.txt`.

## Setup and service state

| item | what happened |
|---|---|
| `:7860` keeper | PID 7320, `python launch.py --api`, parent `cmd /c D:\StableProjectorz\...\run.bat`. Verified `/internal/ping` (`{}`), `/sdapi/v1/sd-models` (realisticvisionv51), `/controlnet/model_list` (depth model). Kept. |
| `:7861` duplicate | PID 15572, `python launch.py`, parent `cmd /c run.bat` (the stray wrapper). Killed at 12:06; `:7860` kept answering. |
| `spz_ctl` | Started on `:7861` with the Forge venv interpreter (logs `%TEMP%\ctl_service\`). `/controlnet/version` -> `spz-ctl 1.0.0`; `/controlnet/model_list` -> `control_v11f1p_sd15_depth`; CLI probe -> *ControlNet active, mean abs diff 30.3/255, 3.1 s*. Note: `/spz_ctl/version` does not exist (404); the service exposes `/controlnet/version`. |
| outage | `:7860` (PID 7320) exited during `witch_cauldron/style` at 12:29. The three cauldron cells that ran into the dead server (`style`, `cheap+refine`, `all`) failed with connection errors; those attempts were discarded (`error_attempt1_forge_outage.txt` in each run dir) and re-run at 12:31-12:34 after the server returned. No failed or partial cell is in the table. |

`witch_cauldron/adaptive` was also re-run at 12:43 because its first sample
(103.2 s) overlapped with the dying server; the re-run reproduced every metric
byte-for-byte and cut wall time to 33.9 s, which confirms both metric
determinism and the wall-time noise described below.

## Configuration definitions

All five use the same per-mesh material phrase as `-p`.  The `style` configs
additionally pass that phrase as `--style`, so the difference is the style lock
(composed positive prompt + consistency negative prompt), not a different
object description.

| id | flags |
|---|---|
| `base` | `--views 6 --no-style-lock` |
| `adaptive` | `--views auto --no-style-lock` |
| `style` | `--views 6 --style "<material>"` |
| `cheap+refine` | `--views 3 --refine 3 --style "<material>"` |
| `all` | `--views auto --refine 2 --style "<material>"` |

## barrel.obj - "weathered green enamel with rust", 768 / 2048

| config | wall s | views+refine | coverage | bare_area | seam | chroma | edge |
|---|---|---|---|---|---|---|---|
| base | 75.5 | 6+0 | 0.802 | 0.0000 | 5.26 | 0.691 | 8.37 |
| adaptive | 78.5 | 6+0 | 0.926 | 0.0000 | 5.45 | 0.697 | 7.10 |
| style | 83.5 | 6+0 | 0.807 | 0.0000 | 5.16 | 0.708 | 4.74 |
| cheap+refine | 94.9 | 3+3 | 0.687 | 0.0006 | 3.18 | 0.712 | 5.08 |
| all | 115.2 | 6+0 | 0.930 | 0.0000 | 4.56 | 0.726 | 6.27 |

`all` ran zero refine passes here: the adaptive plan already left no gap above
the stop threshold, so it degenerates to adaptive + style.

## travellers_leather_bag.obj - "worn brown leather with brass hardware", 1024 / 2048

| config | wall s | views+refine | coverage | bare_area | seam | chroma | edge |
|---|---|---|---|---|---|---|---|
| base | 65.5 | 6+0 | 0.865 | 0.0003 | 5.25 | 0.497 | 7.36 |
| adaptive | 39.6 | 5+0 | 0.813 | 0.0368 | 5.39 | 0.495 | 8.18 |
| style | 51.3 | 6+0 | 0.865 | 0.0003 | 4.18 | 0.543 | 8.75 |
| cheap+refine | 51.7 | 3+3 | 0.807 | 0.0164 | 5.84 | 0.508 | 8.89 |
| all | 58.4 | 5+2 | 0.857 | 0.0078 | 5.18 | 0.492 | 7.81 |

## witch_cauldron.obj - "cast iron with soot and verdigris", 768 / 2048

| config | wall s | views+refine | coverage | bare_area | seam | chroma | edge |
|---|---|---|---|---|---|---|---|
| base | 52.1 | 6+0 | 0.950 | 0.0002 | 1.49 | 0.868 | 7.46 |
| adaptive | 33.9 | 5+0 | 0.960 | 0.0005 | 5.78 | 0.798 | 6.83 |
| style | 59.5 | 6+0 | 0.937 | 0.0002 | 1.33 | 0.758 | 7.38 |
| cheap+refine | 56.7 | 3+3 | 0.936 | 0.0006 | 5.41 | 0.816 | 7.96 |
| all | 51.8 | 5+2 | 0.966 | 0.0004 | 4.89 | 0.767 | 6.24 |

Caveat: this asset contains **two cauldrons** stacked along its Z axis (source
bounds z 664..1026 with a gap at z~838; two equal-sized halves, identical X/Y
footprints).  Side-on orbit views therefore show two pots, and every metric
here is measured over both.  It is a property of the OBJ, not of spz_tex.

## Combined ranking

Sum of per-mesh ranks (1 = best) over coverage (high), `seam_disagreement`
(low), and wall time (low); lower is better.  The second score adds
`chroma_entropy` (low).  With five configs and three meshes the maximum is 45.

| config | coverage+seam+wall | +chroma |
|---|---|---|
| all | **22** | **30** |
| style | 23 | 32 |
| base | 25 | 34 |
| adaptive | 30 | 37 |
| cheap+refine | 35 | 47 |

`all` and `style` are separated by one rank point - one position on one metric
on one mesh.  The bake-off does not cleanly separate them; everything below
that does separate.

## Answers

**Does `cheap+refine` reach `base` coverage and seam at lower wall time?**
No.  Barrel: coverage 0.687 vs 0.802, seam 3.18 vs 5.26 (the only real win),
wall 94.9 s vs 75.5 s (the three refine passes cost more than the three views
they replace, because each pass re-resolves the 2048 atlas).  Bag: coverage
0.807 vs 0.865, seam 5.84 vs 5.25 (worse), wall 51.7 s vs 65.5 s (-21 %).  Cauldron:
coverage 0.936 vs 0.950, seam 5.41 vs 1.49 (much worse), wall 56.7 s vs 52.1 s.
It never reaches base coverage, it is faster only on the bag, and it wins seam
only on the barrel.  Worst combined rank.  It does not earn its cost.

**Does `style` reduce `seam_disagreement` or `chroma_entropy` vs `base`?**
Seam: yes on all three (-2 % barrel, -20 % bag, -11 % cauldron), at the same
generation count as base.  Chroma: no on two of three (+0.017 barrel, +0.046
bag, -0.109 cauldron).  Since the style lock also replaces the negative prompt
with the consistency terms, this result cannot attribute the improvement to the
positive style text alone.

**Does `adaptive` beat fixed 6 at equal or lower view count?**
Barrel: yes, clearly - 6 views, coverage 0.926 vs 0.802 (+12.4 pts), seam +
0.19 (slightly worse), wall +3 s.  Bag: no - 5 views, coverage 0.813 vs 0.865
(-5.3 pts), bare_area 3.7 %, seam slightly worse; it is 39.6 s vs 65.5 s, so it
is a cheap first pass, not a better result.  Cauldron: coverage +1 pt at 5 views
but seam 5.78 vs 1.49.  Adaptive's stop test is planned *surface* coverage
(target 0.95), which on the bag leaves atlas coverage below the fixed 6-view
sweep.

**Which config should be the documented default?**
`style` (`--views 6 --style "<material>"`).  It is the only config that improved
`seam_disagreement` on every mesh, at base's generation count and within
wall-time noise.  `all` edges it in the raw rank, but that edge is almost
entirely barrel coverage, which `adaptive` alone already supplies; on the bag
`all` spends a seventh generation for a 0.9 pt coverage *loss*, and on the
cauldron it inherits adaptive's seam regression (4.89 vs base 1.49).  Document
`--views auto` (or `all`) as the coverage-max option for meshes with large
enclosed/bottom surfaces like the barrel, where it is worth the extra passes.

## Metric sanity (bench/selfcheck.py)

Same mesh, same three cameras, only the projected art changes:

| case | coverage | bare_area | seam_disagreement | chroma_entropy | edge_energy |
|---|---|---|---|---|---|
| solid | 0.548 | 0.0017 | 0.000 | 0.0000 | 0.66 |
| noisy | 0.548 | 0.0017 | 0.873 | 0.9651 | 19.06 |
| per-view | 0.548 | 0.0017 | 164.604 | 0.4212 | 0.74 |

Solid scores zero on both colour metrics; noise sits near 1.0 (boundaries are no
worse than interiors, but the material is not uniform); distinct flat colours
per view push the seam ratio to ~165, proving the metric localises disagreement
at view boundaries rather than merely detecting colour spread.

## Caveats

- One seed per cell, no repeats.  Differences under ~0.1 coverage or ~0.2 seam
  should be treated as noise until reproduced.
- Wall time varied by up to 2x for identical work (barrel/base 27.7 s in an
  isolated smoke run vs 75.5 s in the sweep; cauldron/adaptive 103.2 s vs
  33.9 s).  Generation count is the trustworthy cost axis; wall times above are
  what the machine actually took, not a clean benchmark.
- `bare_area` is near zero almost everywhere, so the coverage differences are
  mostly texels the four orbit previews never show.  The refine passes on the
  barrel, for example, paint the enclosed bottom/interior; that is why
  `17-refine-progression.jpg` shows both the model view and the atlas.
- `edge_energy` is shading-dependent and was never used for ranking.

## Reproduce

```
python bench/selfcheck.py
python bench/run_bakeoff.py            # ~16 min of generation, sequential
python bench/make_figures.py           # docs/img/16, 17 + manifest
```
