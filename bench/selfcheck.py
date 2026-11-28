"""Prove the rubric discriminates: solid vs noisy vs per-view atlases.

The three cases below all use the same mesh, the same three cameras and the
same ``UvBaker``; only the *art* projected into the atlas changes.  That makes
the test a controlled one:

``solid``
    Every view projects one flat colour.  A perfectly consistent material:
    ``seam_disagreement`` should be ``0`` and ``chroma_entropy`` should be
    ``0`` (one hue/saturation bin).

``noisy``
    Every view projects per-texel uniform RGB noise.  There is no seam
    structure at all, so view boundaries are statistically no worse than
    interiors and ``seam_disagreement`` should sit near ``1.0``; the colour
    spread should push ``chroma_entropy`` towards its maximum.

``per-view``
    Each view projects a different flat colour.  This is the failure mode the
    seam metric exists for: interiors are flat (zero disagreement) and every
    view boundary is a hue jump.  ``seam_disagreement`` must go far above
    ``1.0``.  It is included because solid-vs-noise alone cannot show that the
    metric *localises* disagreement to view boundaries.

Run::

    python bench/selfcheck.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.rubric import score
from spz_tex.coverage import plan_views
from spz_tex.geometry import build_uv_layout, load_mesh
from spz_tex.project import UvBaker
from spz_tex.renderer import render_view

BACKGROUND = (28, 28, 28)
RES = 512
ATLAS = 1024

#: Set this to the directory holding the project's reference meshes.
MESHES_ENV = "SPZ_TEST_MESHES"
LOCAL_MESHES = Path(__file__).resolve().parents[1] / "test_meshes"


def _barrel() -> Path:
    """Resolve ``barrel.obj`` from the env var or a repo-local ``test_meshes/``."""
    directories = []
    if os.environ.get(MESHES_ENV):
        directories.append(Path(os.environ[MESHES_ENV]))
    directories.append(LOCAL_MESHES)
    for directory in directories:
        candidate = directory / "barrel.obj"
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "barrel.obj not found; set "
        f"{MESHES_ENV} to the directory that contains the reference meshes "
        f"(searched: {', '.join(str(d) for d in directories)})"
    )


def _bake(mesh, layout, views, art_for) -> Image.Image:
    baker = UvBaker(mesh, layout, ATLAS)
    for index, view in enumerate(views):
        baker.add(view, render_view(mesh, view), art_for(index, view), 2.0)
    atlas = baker.result(background=BACKGROUND, dilate_px=5)
    metrics = score(mesh, layout, atlas, baker, res=384, preview_view_count=4)
    # ``score`` needs the same baker the atlas came from; return both.
    return atlas, metrics, baker


def main() -> int:
    mesh = load_mesh(_barrel())
    layout = build_uv_layout(mesh)
    views = plan_views(mesh, 3, width=RES, height=RES)

    rng = np.random.default_rng(20261125)

    def flat(index: int, _view) -> Image.Image:
        return Image.new("RGB", (RES, RES), (128, 96, 72))

    def noisy(index: int, _view) -> Image.Image:
        return Image.fromarray(
            rng.integers(0, 256, size=(RES, RES, 3), dtype=np.uint8), "RGB"
        )

    palette = [(196, 64, 48), (60, 148, 84), (56, 84, 186)]

    def per_view(index: int, _view) -> Image.Image:
        return Image.new("RGB", (RES, RES), palette[index % len(palette)])

    cases = [("solid", flat), ("noisy", noisy), ("per-view", per_view)]
    rows = []
    for name, art_for in cases:
        _atlas, metrics, _baker = _bake(mesh, layout, views, art_for)
        rows.append((name, metrics))

    header = (
        f"{'case':<10} {'coverage':>9} {'bare_area':>10} "
        f"{'seam_disagree':>14} {'chroma_entropy':>15} {'edge_energy':>12}"
    )
    print(header)
    print("-" * len(header))
    for name, metrics in rows:
        print(
            f"{name:<10} {metrics['coverage']:>9.3f} {metrics['bare_area']:>10.4f} "
            f"{metrics['seam_disagreement']:>14.3f} "
            f"{metrics['chroma_entropy']:>15.4f} "
            f"{metrics['edge_energy']:>12.2f}"
        )

    solid = dict(rows)["solid"]
    noisy = dict(rows)["noisy"]
    per_view = dict(rows)["per-view"]

    checks = [
        (
            "chroma_entropy: solid < noisy",
            solid["chroma_entropy"] < noisy["chroma_entropy"],
            f"{solid['chroma_entropy']:.4f} < {noisy['chroma_entropy']:.4f}",
        ),
        (
            "seam_disagreement: solid < noisy",
            solid["seam_disagreement"] < noisy["seam_disagreement"],
            f"{solid['seam_disagreement']:.3f} < {noisy['seam_disagreement']:.3f}",
        ),
        (
            "noisy seam_disagreement near 1 (no seam structure)",
            0.7 <= noisy["seam_disagreement"] <= 1.3,
            f"{noisy['seam_disagreement']:.3f}",
        ),
        (
            "seam_disagreement localises per-view jumps (per-view >> 1)",
            per_view["seam_disagreement"] > 1.5,
            f"{per_view['seam_disagreement']:.3f}",
        ),
        (
            "per-view chroma_entropy bounded by noise",
            per_view["chroma_entropy"] < noisy["chroma_entropy"],
            f"{per_view['chroma_entropy']:.4f} < {noisy['chroma_entropy']:.4f}",
        ),
    ]

    print()
    failures = 0
    for label, ok, numbers in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {numbers}")
        failures += 0 if ok else 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
