"""spz_tex - prompt-to-texture CLI for arbitrary meshes.

The projection pipeline is ported from StableProjectorz (AGPL-3.0,
https://github.com/IgorAherne/StableProjectorz): render linear depth from a
camera, generate a depth-controlled image with Stable Diffusion (A1111/Forge),
then back-project that image into the mesh's UV space with facing weighting and
seam dilation.
"""

__version__ = "0.1.0"

from .types import (  # noqa: F401
    GenerationRequest,
    GenerationResult,
    MeshData,
    UvLayout,
    UvLayoutError,
    ViewRender,
    ViewSpec,
)

__all__ = [
    "GenerationRequest",
    "GenerationResult",
    "MeshData",
    "UvLayout",
    "UvLayoutError",
    "ViewRender",
    "ViewSpec",
    "__version__",
]
