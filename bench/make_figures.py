"""Build the bake-off figures and append the result table to the manifest.

Reads ``<tmp>/bakeoff/results.json`` plus the saved atlases, renders each
figure panel from the *saved atlas* through the same UV layout the CLI used
(``load_mesh`` + ``build_uv_layout`` are deterministic), and writes:

``docs/img/16-bakeoff.jpg``
    Five barrel configs in one row, each labelled with coverage and
    ``seam_disagreement``.

``docs/img/17-refine-progression.jpg``
    Barrel ``cheap+refine`` at three atlas states: before the refine passes,
    after pass 1, and after the last pass, labelled with coverage.  The stage
    images were snapshotted by ``bench/run_bakeoff.py`` from the live baker.

Both images are downscaled into a <=1400 px canvas and saved as JPEG q88.  The
per-run numbers are appended to ``docs/img/manifest.json`` under ``bakeoff``.

Run::

    python bench/make_figures.py
    python bench/make_figures.py --no-manifest
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont

from spz_tex import preview as preview_mod
from spz_tex.coverage import frame_view
from spz_tex.geometry import build_uv_layout, load_mesh

REPO = Path(__file__).resolve().parents[1]
#: Scratch space of a bake-off run: ``bench/run_bakeoff.py`` writes here, and
#: the platform temporary directory keeps the script importable on any OS.
ROOT = Path(tempfile.gettempdir()) / "bakeoff"
MESHES = ROOT / "meshes"
DOCS = REPO / "docs" / "img"
MANIFEST = DOCS / "manifest.json"

BACKGROUND = (24, 24, 24)
TEXT = (232, 232, 232)
MUTED = (168, 168, 168)
MAX_WIDTH = 1400

CONFIG_ORDER = ["base", "adaptive", "style", "cheap+refine", "all"]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (["C:/Windows/Fonts/seguisb.ttf"] if bold else []) + [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _representative(mesh, layout, atlas: Image.Image, res: int) -> Image.Image:
    """One lit orbit view at azimuth 35 degrees, the same camera everywhere."""
    import math

    elevation = math.radians(12.0)
    azimuth = math.radians(35.0)
    direction = [
        math.sin(azimuth) * math.cos(elevation),
        math.sin(elevation),
        math.cos(azimuth) * math.cos(elevation),
    ]
    view = frame_view(
        mesh, direction, fov_y_deg=40.0, margin=1.15, width=res, height=res
    )
    return preview_mod.render_textured(
        mesh, atlas, layout, view, background=(28, 28, 28)
    )


def figure_bakeoff(records: list[dict]) -> Path:
    mesh = load_mesh(MESHES / "barrel.obj")
    layout = build_uv_layout(mesh)

    margin, gap = 12, 8
    panel = (MAX_WIDTH - 2 * margin - (len(CONFIG_ORDER) - 1) * gap) // len(
        CONFIG_ORDER
    )
    header_h, caption_h = 54, 54
    canvas = Image.new(
        "RGB", (MAX_WIDTH, header_h + panel + caption_h + margin), BACKGROUND
    )
    draw = ImageDraw.Draw(canvas)
    title_font = _font(20, bold=True)
    label_font = _font(16, bold=True)
    note_font = _font(14)

    draw.text(
        (margin, 12),
        "barrel.obj bake-off - five view/style/refine configs, one camera each",
        font=title_font,
        fill=TEXT,
    )
    draw.text(
        (margin, 34),
        "Forge :7860, seed 20261125, 12 steps, cfg 5, atlas 2048 - "
        "coverage / seam_disagreement",
        font=note_font,
        fill=MUTED,
    )

    by_config = {
        record["config"]: record for record in records if record["mesh"] == "barrel"
    }
    for index, config_id in enumerate(CONFIG_ORDER):
        record = by_config.get(config_id)
        if record is None:
            continue
        atlas = Image.open(record["atlas_path"]).convert("RGB")
        preview = _representative(mesh, layout, atlas, panel)
        x = margin + index * (panel + gap)
        y = header_h
        canvas.paste(preview, (x, y))

        metrics = record["metrics"]
        draw.text((x, y + panel + 6), config_id, font=label_font, fill=TEXT)
        cost = f"{record['elapsed_s']:.0f}s - {record['views']}+{record['refine_views']} gen"
        draw.text((x, y + panel + 25), cost, font=note_font, fill=MUTED)
        draw.text(
            (x, y + panel + 41),
            f"cov {metrics['coverage']:.3f}   seam {metrics['seam_disagreement']:.2f}",
            font=note_font,
            fill=TEXT,
        )

    out = DOCS / "16-bakeoff.jpg"
    canvas.save(out, format="JPEG", quality=88, optimize=True)
    return out


def figure_refine(records: list[dict]) -> Path:
    """Three atlas states, each shown over its model preview.

    The model render is nearly identical across the stages: the gap passes
    fill texels that seam dilation had already smeared a plausible colour
    into, and most of the newly weighted area is enclosed geometry (inner
    walls, bottom disc) that an orbit camera barely sees.  The atlas row is
    where the change is visible, so both rows are shown instead of pretending
    the model render tells the story.
    """
    record = next(
        item
        for item in records
        if item["mesh"] == "barrel" and item["config"] == "cheap+refine"
    )
    stages = {stage["tag"]: stage for stage in record["stages"]}
    panels = [
        ("before_refine", "3 views, before refine"),
        ("pass1", "after refine pass 1"),
        ("pass3", "after refine pass 3"),
    ]
    margin, gap = 20, 10
    total = 3
    panel = (MAX_WIDTH - 2 * margin - (total - 1) * gap) // total
    header_h, caption_h = 62, 50
    canvas = Image.new(
        "RGB",
        (
            2 * margin + total * panel + (total - 1) * gap,
            header_h + 2 * panel + 6 + caption_h,
        ),
        BACKGROUND,
    )
    draw = ImageDraw.Draw(canvas)
    title_font = _font(20, bold=True)
    label_font = _font(17, bold=True)
    note_font = _font(14)

    draw.text(
        (margin, 12),
        "barrel.obj - cheap+refine progression: model view (top) and atlas (bottom)",
        font=title_font,
        fill=TEXT,
    )
    draw.text(
        (margin, 36),
        "3 base views then 3 gap passes; orbit render barely changes because "
        "dilation had already smeared colour into the holes - the atlas row "
        "shows the real gain",
        font=note_font,
        fill=MUTED,
    )

    for index, (tag, label) in enumerate(panels):
        stage = stages.get(tag)
        if stage is None:
            continue
        x = margin + index * (panel + gap)
        preview = (
            Image.open(stage["path"])
            .convert("RGB")
            .resize((panel, panel), Image.LANCZOS)
        )
        atlas = (
            Image.open(str(Path(stage["path"]).with_name(f"stage_{tag}_atlas.png")))
            .convert("RGB")
            .resize((panel, panel), Image.LANCZOS)
        )
        canvas.paste(preview, (x, header_h))
        canvas.paste(atlas, (x, header_h + panel + 6))
        y_text = header_h + 2 * panel + 12
        draw.text((x, y_text), label, font=label_font, fill=TEXT)
        draw.text(
            (x, y_text + 24),
            f"coverage {stage['coverage']:.3f}",
            font=note_font,
            fill=TEXT,
        )

    out = DOCS / "17-refine-progression.jpg"
    canvas.save(out, format="JPEG", quality=88, optimize=True)
    return out


def _json_number(value):
    """JSON has no inf/nan: emit a readable string instead."""
    if isinstance(value, float) and (value == float("inf") or math.isnan(value)):
        return "inf" if value > 0 else "-inf"
    return value


def update_manifest(records: list[dict], files: list[Path]) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    table = []
    for record in records:
        metrics = record["metrics"]
        table.append(
            {
                "mesh": record["mesh"],
                "config": record["config"],
                "prompt": record["effective_prompt"],
                "res": record["res"],
                "atlas": record["atlas"],
                "steps": record["steps"],
                "cfg": record["cfg"],
                "seed": record["seed"],
                "elapsed_s": record["elapsed_s"],
                "views": record["views"],
                "refine_views": record["refine_views"],
                "generations": record["total_generations"],
                "coverage": round(metrics["coverage"], 4),
                "bare_area": round(metrics["bare_area"], 5),
                "seam_disagreement": _json_number(
                    round(metrics["seam_disagreement"], 4)
                    if metrics["seam_disagreement"] != float("inf")
                    else metrics["seam_disagreement"]
                ),
                "chroma_entropy": round(metrics["chroma_entropy"], 4),
                "edge_energy": round(metrics["edge_energy"], 3),
                "coverage_before_refine": record["coverage_before_refine"],
            }
        )

    manifest["bakeoff"] = {
        "date": date.today().isoformat(),
        "server": "http://127.0.0.1:7860 (Forge, SD1.5 realisticvisionv51_v51vae)",
        "seed": 20261125,
        "sampler": "DPM++ 2M / Karras",
        "steps": 12,
        "cfg": 5.0,
        "atlas": 2048,
        "res": {"barrel": 768, "witch_cauldron": 768, "travellers_leather_bag": 1024},
        "configs": {
            "base": "--views 6 --no-style-lock",
            "adaptive": "--views auto --no-style-lock",
            "style": "--views 6 --style <material phrase>",
            "cheap+refine": "--views 3 --refine 3 --style <material phrase>",
            "all": "--views auto --refine 2 --style <material phrase>",
        },
        "metric_notes": records[0]["metrics"]["metric_notes"],
        "method": (
            "In-process run_texture sweep; the UvBaker is captured at runtime so "
            "the seam metric can read dominant_view_map. Every config gets the "
            "same per-mesh material phrase as -p; style configs additionally "
            "pass it as --style, so the comparison isolates the style lock. "
            "Metrics from bench/rubric.py: coverage=UvBaker.coverage(); "
            "bare_area=mean silhouette fraction that renders as the empty-atlas "
            "reference over 4 orbit views; seam_disagreement=mean chromaticity "
            "distance across dominant-view boundaries / same-view neighbours "
            "(1.0 = no seam); chroma_entropy=normalised hue x saturation "
            "entropy of written texels; edge_energy=mean preview luma gradient "
            "(reported, not ranked)."
        ),
        "outage_note": (
            "Forge on :7860 exited during witch_cauldron/style at 12:29; the "
            "three witch_cauldron rows for style, cheap+refine and all failed "
            "with connection errors and were deleted from results.json and "
            "re-run after the server returned. No failed or partial cell is "
            "in the table; failed attempts are kept as "
            "error_attempt1_forge_outage.txt in their run directories."
        ),
        "figures": ["docs/img/16-bakeoff.jpg", "docs/img/17-refine-progression.jpg"],
        "table": table,
    }

    existing = {entry.get("file") for entry in manifest.get("files", [])}
    additions = [
        {
            "file": "docs/img/16-bakeoff.jpg",
            "content": (
                "Barrel bake-off grid: base, adaptive, style, cheap+refine and "
                "all, one lit orbit view each from the saved atlas, labelled "
                "with coverage and seam_disagreement."
            ),
        },
        {
            "file": "docs/img/17-refine-progression.jpg",
            "content": (
                "Barrel cheap+refine progression: atlas after 3 base views, "
                "after refine pass 1 and after pass 3, same camera, labelled "
                "with coverage."
            ),
        },
    ]
    manifest.setdefault("files", [])
    for entry in additions:
        if entry["file"] not in existing:
            manifest["files"].append(entry)

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-manifest", action="store_true")
    args = parser.parse_args(argv)

    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    if len(results) != 15:
        raise SystemExit(f"expected 15 completed runs, found {len(results)}")

    first = figure_bakeoff(results)
    second = figure_refine(results)
    print(f"wrote {first} ({first.stat().st_size / 1024:.0f} KB)")
    print(f"wrote {second} ({second.stat().st_size / 1024:.0f} KB)")

    if not args.no_manifest:
        update_manifest(results, [first, second])
        print(f"updated {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
