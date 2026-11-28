"""Offline test helpers: synthetic meshes and a deterministic fake A1111 client.

Kept out of the test modules so both ``test_pipeline.py`` and ``test_cli.py``
can share the same mesh and fake backend.  Nothing here touches the network.

The real-asset helpers at the bottom are the only place a checkout-dependent
path is resolved.  Nothing in this file requires a file to exist at import
time: a missing asset turns into a ``pytest.skip`` with an actionable message
rather than a hard failure, so a clean clone of the repository still runs the
full suite.
"""

from __future__ import annotations

import math
import os
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spz_tex.types import GenerationRequest, GenerationResult

#: Default atlas background, duplicated so tests can count it without importing
#: the CLI's private parser.
BACKGROUND = (24, 24, 24)

#: Repository root (``tests/`` lives one level down from it).
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------


def sphere_arrays(
    n_lat: int = 12, n_lon: int = 24, theta_margin: float = 0.02
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a UV-mapped sphere as ``(vertices, faces, uvs)``.

    The seam column is duplicated (``u = 0`` and ``u = 1``) and the exact poles
    are trimmed by ``theta_margin`` so every quad is a valid, non-degenerate
    triangle pair.  Winding is counter-clockwise seen from outside, which the
    baker needs for its facing weight.
    """
    thetas = np.linspace(
        theta_margin * math.pi, (1.0 - theta_margin) * math.pi, n_lat + 1
    )
    phis = np.linspace(0.0, 2.0 * math.pi, n_lon + 1)

    vertices: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    for i, theta in enumerate(thetas):
        sin_theta = math.sin(theta)
        cos_theta = math.cos(theta)
        for j, phi in enumerate(phis):
            vertices.append(
                (
                    sin_theta * math.cos(phi),
                    cos_theta,
                    sin_theta * math.sin(phi),
                )
            )
            uvs.append((j / n_lon, 1.0 - i / n_lat))

    stride = n_lon + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))

    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
    )


def write_obj(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
) -> Path:
    """Write a minimal OBJ with optional per-vertex UVs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# spz_tex test mesh"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
    if uvs is not None:
        lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in uvs)
    for a, b, c in np.asarray(faces, dtype=np.int64) + 1:
        if uvs is None:
            lines.append(f"f {a} {b} {c}")
        else:
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_sphere_obj(path: str | Path, **kwargs: int) -> Path:
    """Write :func:`sphere_arrays` to ``path`` as an OBJ."""
    vertices, faces, uvs = sphere_arrays(**kwargs)
    return write_obj(path, vertices, faces, uvs)


def write_no_uv_obj(path: str | Path) -> Path:
    """Write a valid OBJ that deliberately has no texture coordinates."""
    vertices, faces, _ = sphere_arrays(n_lat=4, n_lon=8)
    return write_obj(path, vertices, faces, None)


# ---------------------------------------------------------------------------
# Fake backend
# ---------------------------------------------------------------------------


def fake_art(label: str, size: int = 96) -> Image.Image:
    """Deterministic, label-dependent, definitely-not-flat test image."""
    digest = zlib.crc32(str(label).encode("utf-8"))
    rng = np.random.default_rng(digest)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    x = xs / max(size - 1, 1)
    y = ys / max(size - 1, 1)

    image = np.empty((size, size, 3), dtype=np.float64)
    for channel in range(3):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        frequency = rng.uniform(2.0, 6.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        wave = np.sin(
            2.0 * math.pi * frequency * (x * math.cos(angle) + y * math.sin(angle))
            + phase
        )
        image[..., channel] = 0.5 + 0.32 * wave

    # Clip away from the atlas background (24) so "exact background" counts are
    # meaningful, and add a hard-edged patch for real high-frequency detail.
    patch = rng.integers(0, size // 2, size=2)
    image[
        patch[0] : patch[0] + size // 4, patch[1] : patch[1] + size // 4
    ] *= 0.55
    return Image.fromarray(
        np.clip(np.rint(image * 255.0), 40.0, 220.0).astype(np.uint8), "RGB"
    )


class FakeClient:
    """Minimal A1111 stand-in: ``generate`` plus a ControlNet model picker."""

    #: Model name as Forge reports it: the ``[hash]`` suffix must survive to
    #: the wire payload, because the extension keys its model map on it.
    CONTROLNET_MODEL = "control_v11f1p_sd15_depth [cfd03158]"

    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def pick_depth_controlnet(self, preferred: str | None = None) -> str:
        return preferred or self.CONTROLNET_MODEL

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        return GenerationResult(
            images=[fake_art(req.label)],
            seed=req.seed,
            info={},
            label=req.label,
        )


class MaskAwareFakeClient(FakeClient):
    """A fake that honours ``mask`` the way a true inpaint backend would.

    It returns the deterministic generated art *inside* the mask and the
    request's init image outside it (a hard ``>127`` cut, no feather).  That is
    exactly the invariant growth/refine depend on, so tests can assert that the
    pixels the backend was told to keep really are the init pixels.
    """

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.requests.append(req)
        size = int(req.width or 96)
        art = fake_art(req.label, size=size)
        if req.mask is not None and req.init_image is not None:
            init = req.init_image.convert("RGB")
            if init.size != art.size:
                init = init.resize(art.size, Image.LANCZOS)
            alpha = req.mask.convert("L")
            if alpha.size != art.size:
                alpha = alpha.resize(art.size, Image.NEAREST)
            hard = alpha.point(lambda value: 255 if value > 127 else 0)
            art = Image.composite(art, init, hard)
        return GenerationResult(
            images=[art],
            seed=req.seed,
            info={},
            label=req.label,
        )


class ExplodingClient:
    """Client that fails loudly if the pipeline touches the network/backend."""

    def generate(self, req: GenerationRequest) -> GenerationResult:  # pragma: no cover
        raise AssertionError("backend must not be used")

    def ping(self) -> bool:  # pragma: no cover
        raise AssertionError("backend must not be pinged")

    def current_checkpoint(self) -> str | None:  # pragma: no cover
        raise AssertionError("backend must not be queried")

    def pick_depth_controlnet(self, preferred: str | None = None) -> str:  # pragma: no cover
        raise AssertionError("backend must not be queried")

    def close(self) -> None:  # pragma: no cover
        pass


def count_background(image: Image.Image, background: tuple[int, int, int] = BACKGROUND) -> int:
    """Number of pixels exactly equal to ``background``."""
    array = np.asarray(image.convert("RGB"))
    return int(
        np.count_nonzero(np.all(array == np.asarray(background, dtype=np.uint8), axis=-1))
    )


# ---------------------------------------------------------------------------
# Optional real assets
# ---------------------------------------------------------------------------
#
# A few comparisons are only meaningful on the project's reference meshes
# (``barrel.obj``, ``travellers_leather_bag.obj``, ``witch_cauldron.obj`` and
# the rigged pig GLB).  Those assets are not redistributed, so the lookup below
# is the single place that knows where they might be, and every miss becomes a
# skip instead of an error.  Point ``SPZ_TEST_MESHES`` at the directory that
# holds them to run the optional comparisons; otherwise a repo-local
# ``test_meshes/`` directory is used, and a clean clone simply skips.

#: Directory holding the reference meshes (``barrel.obj``, ...).
TEST_MESHES_ENV = "SPZ_TEST_MESHES"

#: Repo-local drop-in directory for the same assets.
LOCAL_MESH_DIR = REPO_ROOT / "test_meshes"

#: Backend the live (opt-in) tests would talk to.
BACKEND_URL_ENV = "SPZ_BACKEND_URL"

#: Python interpreter of a local Forge venv, for the ``spz_ctl`` service.
FORGE_VENV_ENV = "SPZ_FORGE_VENV"


def asset_dirs() -> list[Path]:
    """Candidate directories for reference assets, highest priority first."""
    candidates: list[Path] = []
    configured = os.environ.get(TEST_MESHES_ENV, "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(LOCAL_MESH_DIR)
    return candidates


def asset_path(name: str) -> Path:
    """Resolve a reference asset, or skip the test with a clear message.

    ``name`` is a file name such as ``"barrel.obj"`` or a relative path inside
    the asset directory.  The first existing candidate wins; if none exists the
    calling test is skipped, naming the variable to set.
    """
    tried: list[Path] = []
    for directory in asset_dirs():
        candidate = directory / name
        tried.append(candidate)
        if candidate.is_file():
            return candidate
    searched = "\n  ".join(str(path) for path in tried)
    pytest.skip(
        f"reference asset {name!r} not found. Set {TEST_MESHES_ENV} to the "
        f"directory that contains it (searched:\n  {searched})"
    )


def has_asset(name: str) -> bool:
    """Whether :func:`asset_path` would find ``name`` without skipping."""
    return any((directory / name).is_file() for directory in asset_dirs())


def optional_asset_path(name: str) -> Path | None:
    """Like :func:`asset_path` but returns ``None`` instead of skipping.

    For tests that have a synthetic fallback and only *add* the real asset as a
    second data point.
    """
    for directory in asset_dirs():
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def backend_url(default: str = "http://127.0.0.1:7860") -> str:
    """A1111/Forge base URL, overridable with ``SPZ_BACKEND_URL``."""
    configured = os.environ.get(BACKEND_URL_ENV, "").strip()
    return configured.rstrip("/") if configured else default


def forge_python(default: str | None = None) -> Path | None:
    """Interpreter of a Forge venv, overridable with ``SPZ_FORGE_VENV``.

    The variable may point at either the venv directory or the interpreter
    itself.  Returns ``None`` when nothing is configured and no ``default`` was
    supplied, so callers can decide whether that is a skip or a failure.
    """
    configured = os.environ.get(FORGE_VENV_ENV, "").strip()
    candidate: Path | None = None
    if configured:
        root = Path(configured).expanduser()
        candidate = root if root.suffix.lower() == ".exe" else root / "Scripts" / "python.exe"
    elif default:
        candidate = Path(default).expanduser()
    if candidate is not None and candidate.is_file():
        return candidate
    return None

