"""Offline tests for the coverage-driven adaptive view planner.

No renderer or network is involved: the planner only reads mesh vertices and
triangle normals, so everything here runs on a synthetic icosphere and, when
``SPZ_TEST_MESHES`` points at it, the project's leather-bag reference mesh.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from support import asset_path

from spz_tex.coverage import (
    coverage_report,
    estimate_coverage,
    face_coverage,
    plan_views,
    plan_views_adaptive,
)
from spz_tex.geometry import load_mesh
from spz_tex.types import MeshData

#: StableProjectorz ships the bag used by the project's own measurements.  It is
#: not redistributed, so this comparison is optional: ``SPZ_TEST_MESHES`` (or a
#: repo-local ``test_meshes/``) must provide it, otherwise the one test that
#: needs it skips instead of failing.
_BAG_NAME = "travellers_leather_bag.obj"


def _mesh(vertices: np.ndarray, faces: np.ndarray) -> MeshData:
    """Wrap raw arrays in :class:`MeshData` (only vertices/faces matter here)."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    return MeshData(
        vertices=vertices,
        faces=faces,
        uvs=np.zeros((vertices.shape[0], 2), dtype=np.float32),
        normals=np.zeros((vertices.shape[0], 3), dtype=np.float32),
        name="coverage-test",
    )


def _icosphere(subdivisions: int = 3) -> MeshData:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
    return _mesh(mesh.vertices, mesh.faces)


def _bag() -> tuple[MeshData, str]:
    """Load the reference bag, skipping the test when it is not available."""
    path = asset_path(_BAG_NAME)
    return load_mesh(path), path.stem


def _directions(views) -> np.ndarray:
    """Unit directions from target to eye for every view."""
    directions = np.asarray(
        [np.asarray(view.eye) - np.asarray(view.target) for view in views],
        dtype=np.float64,
    )
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    return directions / np.maximum(lengths, 1e-12)


def test_plan_views_adaptive_is_deterministic():
    mesh = _icosphere(2)
    first = plan_views_adaptive(mesh, target_coverage=0.95, seed=7)
    second = plan_views_adaptive(mesh, target_coverage=0.95, seed=7)

    assert [view.label for view in first] == [view.label for view in second]
    for left, right in zip(first, second):
        assert np.array_equal(left.eye, right.eye)
        assert np.array_equal(left.target, right.target)
        assert np.array_equal(left.up, right.up)


def test_plan_views_adaptive_always_includes_both_poles():
    mesh = _icosphere(2)
    views = plan_views_adaptive(mesh, target_coverage=0.5, max_views=4, min_views=3)
    labels = [view.label for view in views]

    assert labels[:2] == ["top", "bottom"]
    directions = _directions(views)
    assert directions[0][1] > 0.999
    assert directions[1][1] < -0.999
    assert len(views) <= 4


def test_high_target_on_icosphere_reaches_99_percent_area():
    mesh = _icosphere(3)
    views = plan_views_adaptive(mesh, target_coverage=0.999, max_views=12)
    report = coverage_report(mesh, views)

    assert report["area_fraction"] >= 0.99
    assert len(views) <= 12


def test_adaptive_uses_no_more_views_than_fixed_at_equal_coverage():
    mesh, name = _bag()

    fixed = plan_views(mesh, n_views=6)
    fixed_report = coverage_report(mesh, fixed)

    adaptive = plan_views_adaptive(
        mesh, target_coverage=fixed_report["area_fraction"], max_views=12, min_views=3
    )
    adaptive_report = coverage_report(mesh, adaptive)

    # Reaching the same area with no more cameras than the fixed plan is the
    # efficiency claim; max_views is high so the planner has to earn the cap.
    assert len(adaptive) <= len(fixed), name
    # The fixed 6-view plan may already hit 100%; allow a point of rounding and
    # greedy-lattice slack while still catching a planner that regressed.
    assert adaptive_report["area_fraction"] >= fixed_report["area_fraction"] - 0.01, (
        name
    )


def test_coverage_report_keys_and_ranges():
    mesh = _icosphere(2)
    views = plan_views(mesh, n_views=3)
    report = coverage_report(mesh, views)

    assert set(report) == {"face_fraction", "area_fraction", "worst_direction"}
    assert 0.0 <= report["face_fraction"] <= 1.0
    assert 0.0 <= report["area_fraction"] <= 1.0
    assert isinstance(report["worst_direction"], tuple)
    azimuth, elevation = report["worst_direction"]
    assert 0.0 <= azimuth < 360.0
    assert -90.0 <= elevation <= 90.0
    # Face coverage and the legacy scalar must agree exactly.
    assert report["face_fraction"] == pytest.approx(estimate_coverage(mesh, views))


def test_face_coverage_handles_no_views():
    mesh = _icosphere(1)
    coverage = face_coverage(mesh, [])
    assert coverage.shape == (mesh.face_count,)
    assert not coverage.any()

    report = coverage_report(mesh, [])
    assert report["face_fraction"] == 0.0
    assert report["area_fraction"] == 0.0
