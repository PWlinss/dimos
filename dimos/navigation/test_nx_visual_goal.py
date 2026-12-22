# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
import numpy as np
import pytest

from dimos.navigation.nx_visual_goal import CameraCalibration, VisualGoalError, resolve_visual_goal


def calibration(**changes):
    values = dict(
        verified=True,
        model="pinhole",
        width=100,
        height=100,
        K=[[100, 0, 49.5], [0, 100, 49.5], [0, 0, 1]],
        D=[],
        base_from_optical=[[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
        ground_z_base=-0.3,
    )
    values.update(changes)
    return CameraCalibration(**values)


def solve(points, cal=None, free=lambda x, y: True, reachable=lambda x, y: True):
    return resolve_visual_goal(
        (0.5, 0.5),
        (100, 100),
        cal or calibration(),
        np.eye(4),
        np.asarray(points).reshape(-1, 3),
        free,
        reachable,
    )


def test_surface_standoff_and_background():
    points = [[2, 0, 0], [2.01, 0.01, 0], [1.99, -0.01, 0], [4, 0, 0], [4.1, 0, 0], [2, 0, -0.3]]
    goal = solve(points)
    assert np.allclose(goal.target_odom, [2, 0, 0], atol=0.02)
    assert np.allclose(goal.observation_pose, [1, 0, 0], atol=0.02)
    with pytest.raises(VisualGoalError, match="observation_pose_not_free"):
        solve(points, free=lambda x, y: False)
    with pytest.raises(VisualGoalError, match="observation_pose_unreachable"):
        solve(points, reachable=lambda x, y: False)


def test_widen_sparse_surface_only_at_original_depth():
    sparse = [[2, 0, 0], [2, 0.01, 0], [4, 0, 0]]
    assert solve(sparse + [[2, 0.12, 0]]).target_distance == pytest.approx(2, abs=0.01)
    with pytest.raises(VisualGoalError, match="no_target_surface"):
        solve(sparse + [[4, 0.24, 0]] * 12)


def test_two_foreground_returns_must_not_snap_to_dense_background() -> None:
    sparse = [[2, 0, 0], [2, 0.01, 0]]
    background = [[4, 0.24, 0]] * 12
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        solve(sparse + background)
    assert error.value.diagnostics == {"radius_px": 16, "projected": 14, "supported": 2}
    assert solve(sparse + background + [[2, 0.12, 0]]).target_distance == pytest.approx(np.hypot(2, 0.01))


def test_invalid_or_missing_inputs():
    with pytest.raises(VisualGoalError, match="no_point_cloud"):
        solve([])
    with pytest.raises(VisualGoalError, match="no_target_surface"):
        solve([[2, 0, -0.3]] * 3)
    with pytest.raises(VisualGoalError, match="calibration_unverified"):
        solve([[2, 0, 0]] * 3, calibration(verified=False))
    with pytest.raises(VisualGoalError, match="invalid_intrinsics"):
        solve([[2, 0, 0]] * 3, calibration(K=[1, 2]))
    with pytest.raises(VisualGoalError, match="invalid_distortion"):
        solve([[2, 0, 0]] * 3, calibration(model="fisheye", D=[0] * 5))
    with pytest.raises(VisualGoalError, match="image_size_mismatch"):
        solve([[2, 0, 0]] * 3, calibration(width=101))


@pytest.mark.parametrize("model,d", [("pinhole", []), ("plumb_bob", [0] * 5), ("fisheye", [0] * 4)])
def test_camera_models(model, d):
    assert solve(
        [[2, 0, 0], [2, 0.01, 0], [2, -0.01, 0]], calibration(model=model, D=d)
    ).target_distance == pytest.approx(2)
