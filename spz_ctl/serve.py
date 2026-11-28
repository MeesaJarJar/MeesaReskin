"""Command-line entry point for the standalone depth-ControlNet service.

Run with a torch-capable interpreter whose torch/diffusers match the weights --
normally the Forge venv, whose ``python.exe`` also lives in
``<forge>/webui/venv/Scripts/``::

    python -m spz_ctl.serve --port 7861

``scripts/start-controlnet-ctl.ps1`` wraps this and resolves the interpreter
from ``SPZ_FORGE_VENV`` (or ``SPZ_FORGE_PYTHON``) before falling back to the
recorded default.  Weights are found via ``--ckpt`` / ``--controlnet``, then
``SPZ_CTL_CKPT`` / ``SPZ_CTL_CONTROLNET``, then ``SPZ_FORGE_MODELS``.

The server loads the checkpoint and ControlNet once (about 5-10 s from warm
disk), then serves the A1111 subset on ``127.0.0.1:7861``.  Forge itself is not
imported, started or touched.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .pipeline import DEFAULT_CKPT, DEFAULT_CONTROLNET, CtlEngine

__all__ = ["build_parser", "main"]

_LOG = logging.getLogger("spz_ctl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spz_ctl.serve",
        description=(
            "Standalone SD1.5 depth-ControlNet inference service exposing the "
            "A1111 API subset used by spz-tex."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="bind address (keep it loopback)"
    )
    parser.add_argument(
        "--port", type=int, default=7861, help="port (7860 is usually Forge)"
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="torch device: cuda, cuda:N or cpu",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "fp16", "fp32", "bf16"),
        help="weight dtype; auto = fp16 on CUDA, fp32 on CPU",
    )
    parser.add_argument(
        "--ckpt",
        default=str(DEFAULT_CKPT),
        help="SD1.5 single-file checkpoint (.safetensors/.ckpt)",
    )
    parser.add_argument(
        "--controlnet",
        default=str(DEFAULT_CONTROLNET),
        help="depth ControlNet (.pth/.safetensors), read-only",
    )
    parser.add_argument(
        "--controlnet-name",
        default=None,
        help="name advertised in /controlnet/model_list (default: file stem)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error"),
        help="logging verbosity",
    )
    parser.add_argument("--version", action="version", version=f"spz-ctl {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    print(f"spz-ctl {__version__}: standalone depth-ControlNet service")
    print(f"  checkpoint  {args.ckpt}")
    print(f"  controlnet  {args.controlnet}")
    print(f"  device      {args.device} ({args.dtype})")

    engine = CtlEngine(
        ckpt=args.ckpt,
        controlnet=args.controlnet,
        device=args.device,
        dtype=args.dtype,
        controlnet_name=args.controlnet_name,
    )
    try:
        stats = engine.load()
    except RuntimeError as exc:
        _LOG.error("startup failed: %s", exc)
        return 2

    # Imported lazily so --help and argument errors never pay for FastAPI.
    from .app import create_app

    app = create_app(
        engine,
        checkpoint_path=Path(args.ckpt),
        controlnet_name=engine.controlnet_name,
    )

    peak_gb = stats.peak_vram_bytes / 1024**3
    print(
        f"  loaded in   {stats.seconds:.1f}s "
        f"(ckpt {stats.base_seconds:.1f}s, controlnet "
        f"{stats.controlnet_seconds:.1f}s), peak VRAM {peak_gb:.2f} GiB"
    )
    print(
        f"  model       {Path(args.ckpt).name}  "
        f"({stats.device}, {stats.dtype}, vae scale "
        f"{stats.vae_scaling_factor:.5f})"
    )
    print(f"  listening   http://{args.host}:{args.port}")
    print(f"  CLI         python -m spz_tex MODEL.obj -p \"...\" --port {args.port}")
    sys.stdout.flush()

    import uvicorn

    try:
        uvicorn.run(
            app,
            host=args.host,
            port=int(args.port),
            log_level=args.log_level,
            access_log=False,
        )
    except KeyboardInterrupt:  # pragma: no cover - interactive
        _LOG.info("interrupted")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
