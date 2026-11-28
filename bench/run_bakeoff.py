"""Controlled bake-off of spz-tex view/style/refine configurations.

Runs the five configurations from the brief on three meshes against a live
A1111/Forge (``SPZ_BACKEND_URL``, default ``http://127.0.0.1:7860``) and
records, per run: wall time, number of generated views, the rubric metrics from
:mod:`bench.rubric`, the final atlas and a four-view preview JPEG.  Everything
lands in ``<tmp>/bakeoff`` and a running log is appended to
``<tmp>/bakeoff/log.txt``.

Why the runs are in-process
---------------------------
``python -m spz_tex`` returns the finished atlas but the seam metric needs the
baker's ``dominant_view_map``.  Instead of re-running the pipeline a second time
(which would double the GPU budget) this harness calls
:func:`spz_tex.cli.run_texture` in-process and reads ``RunResult.baker`` (and
``RunResult.refine_passes``).  Only ``cli.refine`` is wrapped, to snapshot the
intermediate refine passes; the exact equivalent command line is written to the
log for every run.

Prompt handling
---------------
Every configuration receives the *same* per-mesh material phrase as ``-p``,
so the object is described identically across the table.  The three ``style``
configurations additionally pass that phrase as ``--style``, which (through
:func:`spz_tex.style.compose_prompt`) appends it plus the material spec to the
positive prompt and replaces the negative prompt with the consistency terms.
The measured difference is therefore the style-lock mechanism itself, not a
different object description.

Run::

    python bench/run_bakeoff.py                # all meshes, all configs
    python bench/run_bakeoff.py --meshes barrel
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.rubric import score
from spz_tex import cli as spz_cli
from spz_tex import preview as preview_mod
from spz_tex.coverage import frame_view

#: Scratch space: the platform temporary directory, so the script imports on
#: any OS without an environment variable being set.
ROOT = Path(tempfile.gettempdir()) / "bakeoff"
LOG = ROOT / "log.txt"
MESHES = ROOT / "meshes"

#: Backend to drive.  ``SPZ_BACKEND_URL`` wins (e.g. the ``spz_ctl`` service on
#: ``http://127.0.0.1:7861``); the historical ``SPZ_SERVER_PORT`` is accepted
#: too, and the default stays Forge's ``127.0.0.1:7860``.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 7860


def _server() -> tuple[str, int]:
    """Host and port of the backend, from the environment when set."""
    url = os.environ.get("SPZ_BACKEND_URL", "").strip()
    if url:
        parsed = urlparse(url if "//" in url else f"//{url}")
        return parsed.hostname or SERVER_HOST, parsed.port or SERVER_PORT
    port = os.environ.get("SPZ_SERVER_PORT", "").strip()
    if port.isdigit():
        return SERVER_HOST, int(port)
    return SERVER_HOST, SERVER_PORT


SERVER_HOST, SERVER_PORT = _server()
SEED = 20261125
STEPS = 12
CFG = 5.0
ATLAS = 2048
PREVIEW_BACKGROUND = (28, 28, 28)

#: mesh stem -> (material phrase, render resolution)
MESH_SPECS = {
    "barrel": ("weathered green enamel with rust", 768),
    "travellers_leather_bag": ("worn brown leather with brass hardware", 768),
    "witch_cauldron": ("cast iron with soot and verdigris", 768),
}

#: bag resolution override: stay comparable with the earlier documented bags
RES_OVERRIDES = {"travellers_leather_bag": 1024}

CONFIGS = [
    ("base", {"views": 6, "style_lock": False}),
    ("adaptive", {"views": "auto", "style_lock": False}),
    ("style", {"views": 6, "use_style": True}),
    ("cheap+refine", {"views": 3, "refine": 3, "use_style": True}),
    ("all", {"views": "auto", "refine": 2, "use_style": True}),
]


# ---------------------------------------------------------------------------
# Logging / plumbing
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def command_line(mesh: Path, config: dict, style: str, res: int, out: Path) -> str:
    """The exact ``python -m spz_tex`` invocation equivalent to this run."""
    parts = [
        "python -m spz_tex",
        f'"{mesh}"',
        f'-p "{style}"',
        f"--views {config['views']}",
        f"--refine {config.get('refine', 0)}",
        f"--res {res}",
        f"--atlas {ATLAS}",
        f"--steps {STEPS}",
        f"--cfg {CFG:g}",
        f"--seed {SEED}",
        f"--host {SERVER_HOST}",
        f"--port {SERVER_PORT}",
        "--no-preview",
        f'--output "{out}"',
    ]
    if config.get("use_style"):
        parts.insert(3, f'--style "{style}"')
    if config.get("style_lock") is False:
        parts.append("--no-style-lock")
    return " ".join(parts)


_safe = re.compile(r"[^A-Za-z0-9._+-]+")


def _slug(config_id: str) -> str:
    return _safe.sub("_", config_id)


#: ``RunResult.baker`` is the baker an in-process ``run_texture`` created, so
#: this benchmark does not need to monkey-patch ``cli.UvBaker`` any more.


def _single_view_preview(mesh, layout, atlas, *, res: int = 480, azimuth: float = 35.0):
    """One representative lit orbit view, used for figures and snapshots."""
    import math

    elevation = math.radians(12.0)
    azimuth_rad = math.radians(azimuth)
    direction = [
        math.sin(azimuth_rad) * math.cos(elevation),
        math.sin(elevation),
        math.cos(azimuth_rad) * math.cos(elevation),
    ]
    view = frame_view(
        mesh, direction, fov_y_deg=40.0, margin=1.15, width=res, height=res
    )
    return preview_mod.render_textured(
        mesh, atlas, layout, view, background=PREVIEW_BACKGROUND
    )


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def run_one(mesh_stem: str, config_id: str, config: dict) -> dict | None:
    style, res = MESH_SPECS[mesh_stem]
    res = RES_OVERRIDES.get(mesh_stem, res)
    mesh_path = MESHES / f"{mesh_stem}.obj"
    out_dir = ROOT / mesh_stem / _slug(config_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "asset"

    kwargs = {
        "prompt": style,
        "views": config["views"],
        "refine_passes": config.get("refine", 0),
        "res": res,
        "atlas": ATLAS,
        "steps": STEPS,
        "cfg": CFG,
        "seed": SEED,
        "port": SERVER_PORT,
        "preview": False,
        "style": style if config.get("use_style") else "",
        "style_lock": config.get("style_lock", True),
        "background": PREVIEW_BACKGROUND,
        "format": "glb",
        "output": stem,
        "work_dir": out_dir / "work",
    }
    command = command_line(mesh_path, config, style, res, stem)
    log(f"RUN  {mesh_stem}/{config_id}  {command}")

    stdout = io.StringIO()
    snapshots: list[dict] = []
    original_refine = spz_cli.refine

    def snapshot(tag: str, baker) -> None:
        atlas = baker.result(background=PREVIEW_BACKGROUND, dilate_px=5)
        image = _single_view_preview(baker.mesh, baker.layout, atlas)
        path = out_dir / f"stage_{tag}.png"
        image.save(path, format="PNG")
        atlas_path = out_dir / f"stage_{tag}_atlas.png"
        atlas.save(atlas_path, format="PNG")
        snapshots.append(
            {"tag": tag, "coverage": float(baker.coverage()), "path": str(path)}
        )

    def refine_wrapper(*args, **refine_kwargs):
        baker = args[0]
        if mesh_stem == "barrel" and config_id == "cheap+refine":
            snapshot("before_refine", baker)
        progress = refine_kwargs.get("progress")

        def chained(record):
            if mesh_stem == "barrel" and config_id == "cheap+refine":
                snapshot(f"pass{record.index}", args[0])
            if progress is not None:
                progress(record)

        refine_kwargs["progress"] = chained
        return original_refine(*args, **refine_kwargs)

    started = time.perf_counter()
    try:
        spz_cli.refine = refine_wrapper
        try:
            result = spz_cli.run_texture(
                mesh_path, stream=stdout, err_stream=stdout, **kwargs
            )
        finally:
            spz_cli.refine = original_refine
    except Exception as exc:  # noqa: BLE001 - one failed run must not kill the sweep
        elapsed = time.perf_counter() - started
        log(f"FAIL {mesh_stem}/{config_id} after {elapsed:.1f}s: {exc!r}")
        (out_dir / "error.txt").write_text(
            f"{exc!r}\n\n{stdout.getvalue()}", encoding="utf-8"
        )
        return None

    elapsed = time.perf_counter() - started
    baker = result.baker
    if baker is None or result.texture is None:
        log(f"FAIL {mesh_stem}/{config_id}: no baker/atlas captured")
        return None

    (out_dir / "stdout.txt").write_text(stdout.getvalue(), encoding="utf-8")
    atlas_path = out_dir / "atlas.png"
    result.texture.save(atlas_path, format="PNG")

    preview = preview_mod.render_orbit(
        baker.mesh, result.texture, baker.layout, n=4, res=512
    )
    sheet = preview_mod.contact_sheet(preview)
    preview_path = out_dir / "preview.jpg"
    sheet.save(preview_path, format="JPEG", quality=88)

    metrics = score(
        baker.mesh, baker.layout, result.texture, baker, res=512, preview_view_count=4
    )
    views = len(result.views)
    refine_views = len(result.refine_passes)
    record = {
        "mesh": mesh_stem,
        "config": config_id,
        "command": command,
        "res": res,
        "atlas": ATLAS,
        "steps": STEPS,
        "cfg": CFG,
        "seed": SEED,
        "elapsed_s": round(elapsed, 2),
        "views": views,
        "refine_views": refine_views,
        "total_generations": views + refine_views,
        "coverage_before_refine": (
            None
            if result.coverage_before_refine is None
            else round(float(result.coverage_before_refine), 4)
        ),
        "effective_prompt": result.effective_prompt,
        "atlas_path": str(atlas_path),
        "preview_path": str(preview_path),
        "stages": snapshots,
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(record, indent=2, allow_nan=True), encoding="utf-8"
    )

    log(
        f"DONE {mesh_stem}/{config_id} {elapsed:7.1f}s  views={views} "
        f"refine={refine_views}  coverage={metrics['coverage']:.3f} "
        f"bare={metrics['bare_area']:.4f} "
        f"seam={metrics['seam_disagreement']:.3f} "
        f"chroma={metrics['chroma_entropy']:.4f} "
        f"edge={metrics['edge_energy']:.2f}"
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--meshes",
        nargs="*",
        default=list(MESH_SPECS),
        choices=list(MESH_SPECS),
        help="mesh stems to run (default: all three)",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=[name for name, _ in CONFIGS],
        choices=[name for name, _ in CONFIGS],
        help="config ids to run (default: all five)",
    )
    args = parser.parse_args(argv)

    if not MESHES.exists():
        raise SystemExit(f"missing prepared meshes: {MESHES}")
    ROOT.mkdir(parents=True, exist_ok=True)
    log("=" * 78)
    log(
        f"bake-off start  python={platform.python_version()}  "
        f"server={SERVER_HOST}:{SERVER_PORT}  seed={SEED}  steps={STEPS}  cfg={CFG:g}"
    )

    results_path = ROOT / "results.json"
    records: list[dict] = []
    if results_path.exists():
        try:
            records = json.loads(results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []

    lookup = {(record["mesh"], record["config"]): i for i, record in enumerate(records)}
    sweep_started = time.perf_counter()
    for mesh_stem in args.meshes:
        for config_id, config in CONFIGS:
            if config_id not in args.configs:
                continue
            record = run_one(mesh_stem, config_id, config)
            if record is None:
                continue
            key = (mesh_stem, config_id)
            if key in lookup:
                records[lookup[key]] = record
            else:
                lookup[key] = len(records)
                records.append(record)
            results_path.write_text(
                json.dumps(records, indent=2, allow_nan=True), encoding="utf-8"
            )

    total = time.perf_counter() - sweep_started
    log(f"bake-off done: {len(records)} run(s) recorded, sweep wall {total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
