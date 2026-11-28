"""Camera construction and depth<->world mapping for spz_tex.

This module is pure math: it never touches a mesh.  It builds the same kind of
pinhole camera that StableProjectorz uses for its ``Depth_UserCamera`` pass and
guarantees a single, linear depth encoding shared by the renderer and the bake:

    depth01 = (distance_along_view_forward - near) / (far - near)

inverted to a click-to-sample pixel grid by :func:`world_from_depth`.  Keeping
the renderer and the back-projection on exactly the same convention is what
makes the projected textures line up.

Conventions
-----------
* World space is right-handed, Y-up (see :mod:`spz_tex.types`).
* ``look_at`` produces a world->camera matrix where the camera looks down
  ``-Z`` and ``+Y`` is up, so view-space ``-z`` is the positive distance in
  front of the camera.
* ``perspective`` produces an OpenGL-style camera->clip matrix (``z`` in
  ``[-1, 1]``); ``w == -z_view`` afterwards.
* Pixel coordinates are continuous and measured from the image's top-left
  corner, so the centre of pixel ``(col, row)`` is at ``(col + 0.5,
  row + 0.5)`` and the geometric image centre is ``(width/2, height/2)``.
"""

from __future__ import annotations

import numpy as np

from .types import ViewSpec

__all__ = [
    "build_view",
    "look_at",
    "perspective",
    "project_points",
    "world_from_depth",
]

#: Smallest allowed frustum extent; also used when guarding degenerate input.
_EPS = 1e-12


def _as_vec3(value: object, name: str) -> np.ndarray:
    """Return ``value`` as a contiguous ``(3,)`` float64 array."""
    vec = np.asarray(value, dtype=np.float64).reshape(-1)
    if vec.size != 3:
        raise ValueError(f"{name} must be a 3-vector, got shape {vec.shape}")
    return vec


def _normalise(vec: np.ndarray) -> np.ndarray:
    """Unit-length copy of ``vec`` (returns a zero vector when it is tiny)."""
    length = float(np.linalg.norm(vec))
    if length <= _EPS:
        return np.zeros_like(vec)
    return vec / length


def look_at(eye, target, up) -> np.ndarray:
    """Build a right-handed world->camera (view) matrix.

    The camera sits at ``eye``, looks at ``target`` and uses ``up`` as its
    approximate up direction.  The resulting matrix maps world-space column
    vectors into camera space where the camera looks down ``-Z``, ``+X`` is
    right and ``+Y`` is up.

    Parameters
    ----------
    eye, target, up:
        World-space 3-vectors.  ``up`` need not be normalised.

    Returns
    -------
    np.ndarray
        ``(4, 4)`` float64 matrix.

    Notes
    -----
    When the view direction is (nearly) parallel to ``up`` the cross product
    degenerates; in that case the world axis least aligned with the view
    direction is used as the up vector instead, which keeps the matrix finite
    and orthonormal.
    """
    eye_v = _as_vec3(eye, "eye")
    target_v = _as_vec3(target, "target")
    up_v = _as_vec3(up, "up")

    forward = target_v - eye_v
    forward_len = float(np.linalg.norm(forward))
    if forward_len <= _EPS:
        # Degenerate: no direction.  Look down -Z in world space.
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward = forward / forward_len

    up_v = _normalise(up_v)
    if float(np.linalg.norm(up_v)) <= _EPS:
        up_v = np.array([0.0, 1.0, 0.0])

    right = np.cross(forward, up_v)
    if float(np.linalg.norm(right)) <= 1e-8:
        # Looking straight along `up` (or its negation): choose the world axis
        # that is least parallel to the view direction as a fallback up.
        axis = np.zeros(3)
        axis[int(np.argmin(np.abs(forward)))] = 1.0
        up_v = axis
        right = np.cross(forward, up_v)

    right = _normalise(right)
    true_up = np.cross(right, forward)

    view = np.eye(4, dtype=np.float64)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[0, 3] = -float(np.dot(right, eye_v))
    view[1, 3] = -float(np.dot(true_up, eye_v))
    view[2, 3] = float(np.dot(forward, eye_v))
    return view


def perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Build an OpenGL-style camera->clip projection matrix.

    Parameters
    ----------
    fov_y_deg:
        Full vertical field of view in degrees, in ``(0, 180)``.
    aspect:
        ``width / height`` of the render target.
    near, far:
        Positive view-space distances with ``near < far``.

    Returns
    -------
    np.ndarray
        ``(4, 4)`` float64 matrix mapping camera space to clip space with
        ``z`` in ``[-1, 1]`` (``w_clip == -z_view``).
    """
    fov_y_deg = float(fov_y_deg)
    aspect = float(aspect)
    near = float(near)
    far = float(far)

    if not 0.0 < fov_y_deg < 180.0:
        raise ValueError(f"fov_y_deg must be in (0, 180), got {fov_y_deg!r}")
    if aspect <= 0.0 or not np.isfinite(aspect):
        raise ValueError(f"aspect must be positive and finite, got {aspect!r}")
    if near <= 0.0 or far <= near:
        raise ValueError(
            f"requires 0 < near < far, got near={near!r}, far={far!r}"
        )

    tan_half = np.tan(np.radians(fov_y_deg) * 0.5)
    f = 1.0 / tan_half

    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


def build_view(
    eye,
    target,
    up=(0.0, 1.0, 0.0),
    fov_y_deg: float = 40.0,
    near: float | None = None,
    far: float | None = None,
    width: int = 1024,
    height: int = 1024,
) -> ViewSpec:
    """Assemble a :class:`~spz_tex.types.ViewSpec` with view/proj baked in.

    ``near``/``far`` default to values derived from the eye->target distance:
    ``near = max(0.01, 0.01 * distance)`` and ``far = max(near + 0.01,
    10 * distance)``.  Callers that know the model's extent (notably
    :func:`spz_tex.coverage.frame_view`) should pass explicit planes.
    """
    eye_v = _as_vec3(eye, "eye")
    target_v = _as_vec3(target, "target")
    up_v = _as_vec3(up, "up")
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"width/height must be positive, got {width}x{height}")

    distance = float(np.linalg.norm(target_v - eye_v))
    if near is None:
        near = max(0.01, distance * 0.01)
    if far is None:
        far = max(float(near) + 0.01, distance * 10.0)

    near = float(near)
    far = float(far)
    if far <= near:
        # Keep the ViewSpec constructible; perspective() would reject this.
        far = near + max(0.01, near * 0.01)

    view_matrix = look_at(eye_v, target_v, up_v)
    proj_matrix = perspective(fov_y_deg, width / height, near, far)

    return ViewSpec(
        eye=eye_v,
        target=target_v,
        up=up_v,
        fov_y_deg=float(fov_y_deg),
        near=near,
        far=far,
        width=width,
        height=height,
        view=view_matrix,
        proj=proj_matrix,
    )


def _pixel_ndc_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """NDC x/y for pixel centres, shaped ``(H, W)``.

    Matches the pixel convention used by :func:`project_points`: pixel centre
    ``(col, row)`` maps to NDC ``x = (col + 0.5) / W * 2 - 1`` and ``y = 1 -
    (row + 0.5) / H * 2``.
    """
    cols = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    rows = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0
    return np.broadcast_to(rows[:, None], (height, width)).copy(), np.broadcast_to(
        cols[None, :], (height, width)
    ).copy()


def world_from_depth(view: ViewSpec, depth01: np.ndarray) -> np.ndarray:
    """Back-project a linear depth image into world-space positions.

    ``depth01`` is ``(H, W)`` with the StableProjectorz encoding documented at
    the top of this module (0 at the near plane, 1 at the far plane, linear in
    distance along the camera's forward axis).  Values are clamped to
    ``[0, 1]``.

    Returns
    -------
    np.ndarray
        ``(H, W, 3)`` float32 world-space positions.
    """
    if view.view is None or view.proj is None:
        raise ValueError("ViewSpec is missing view/proj matrices")

    depth = np.asarray(depth01, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"depth01 must be (H, W), got shape {depth.shape}")
    height, width = depth.shape

    near = float(view.near)
    far = float(view.far)
    distance = near + np.clip(depth, 0.0, 1.0) * (far - near)

    tan_half = np.tan(np.radians(float(view.fov_y_deg)) * 0.5)
    aspect = float(view.width) / float(view.height)

    ndc_y, ndc_x = _pixel_ndc_grid(height, width)
    cam_x = ndc_x * distance * tan_half * aspect
    cam_y = ndc_y * distance * tan_half
    cam_z = -distance

    cam_h = np.stack(
        (cam_x, cam_y, cam_z, np.ones_like(distance)), axis=-1
    ).reshape(-1, 4)
    world = cam_h @ np.linalg.inv(np.asarray(view.view, dtype=np.float64)).T
    return world[:, :3].reshape(height, width, 3).astype(np.float32)


def project_points(
    view: ViewSpec, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project world-space points into pixels and linear depth.

    Parameters
    ----------
    view:
        Camera with populated ``view``/``proj`` matrices.
    points:
        ``(N, 3)`` world-space positions.

    Returns
    -------
    pixel_xy:
        ``(N, 2)`` float32 pixel coordinates in the same convention as
        :func:`world_from_depth` (``(width/2, height/2)`` is the centre).
        Points outside the image are not clipped; callers can test bounds.
    depth01:
        ``(N,)`` float32 linear depth, clamped to ``[0, 1]``.  Points behind
        the camera clamp to 0.
    """
    if view.view is None or view.proj is None:
        raise ValueError("ViewSpec is missing view/proj matrices")

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), got shape {pts.shape}")
    if pts.shape[0] == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    hom = np.concatenate(
        (pts, np.ones((pts.shape[0], 1), dtype=np.float64)), axis=1
    )

    view_matrix = np.asarray(view.view, dtype=np.float64)
    clip = hom @ (np.asarray(view.proj, dtype=np.float64) @ view_matrix).T
    w = clip[:, 3]

    # Avoid division by ~0 for points exactly on the camera plane.
    safe_w = np.where(np.abs(w) < 1e-9, np.copysign(1e-9, w), w)
    ndc = clip[:, :3] / safe_w[:, None]

    width = float(view.width)
    height = float(view.height)
    pixel_x = (ndc[:, 0] + 1.0) * 0.5 * width
    pixel_y = (1.0 - ndc[:, 1]) * 0.5 * height
    pixel_xy = np.stack((pixel_x, pixel_y), axis=1).astype(np.float32)

    cam = hom @ view_matrix.T
    distance = -cam[:, 2]
    span = float(view.far) - float(view.near)
    depth01 = np.clip((distance - float(view.near)) / span, 0.0, 1.0)

    return pixel_xy, depth01.astype(np.float32)
