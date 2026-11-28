"""Standalone depth-ControlNet inference service for spz-tex.

This package is deliberately independent of the Forge WebUI: it loads the
checkpoint and the depth ControlNet directly with diffusers and exposes the
A1111 HTTP subset that :class:`spz_tex.a1111.A1111Client` already speaks.
Nothing in here is imported by :mod:`spz_tex` and nothing writes into the Forge
installation.

Modules
-------
protocol
    Pure payload parsing and response-info building (stdlib only, unit-testable
    without torch).
pipeline
    diffusers model loading, scheduler mapping and single-worker inference.
interrogate
    Lazy BLIP captioning for ``/sdapi/v1/interrogate`` (shares the GPU lock).
app
    FastAPI routes.
serve
    Command-line entry point.

``import spz_ctl`` stays cheap: torch/diffusers are only imported by
:mod:`spz_ctl.pipeline`.
"""

from __future__ import annotations

__all__ = ["__version__"]

#: Reported by ``GET /controlnet/version`` and used in startup banners.
__version__ = "1.0.0"
