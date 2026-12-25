# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
import numpy as np
import pytest

from dimos.navigation.nx_visual_goal import (
    CameraCalibration,
    VisualGoal,
    VisualGoalError,
    local_floor_z,
    resolve_visual_goal,
)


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
    assert error.value.diagnostics == {
        "radius_px": 16, "projected": 14, "supported": 2,
        "height_rejected": 0, "depth_rejected": 12, "depth_tolerance_m": 0.15,
        "reference_depth_m": 2.0,
    }
    assert solve(sparse + background + [[2, 0.12, 0]]).target_distance == pytest.approx(np.hypot(2, 0.01))


def test_depth_rejection_separates_low_points_from_other_layers() -> None:
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        solve([[2, 0, 0], [2.14, 0, 0], [2.16, 0, 0], [2, 0, -0.3]])
    info = error.value.diagnostics
    assert info["reference_depth_m"] == 2.0 and info["supported"] == 2
    assert info["height_rejected"] == info["depth_rejected"] == 1
    assert info["projected"] == 4


def test_zero_projected_points_has_no_reference_depth() -> None:
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        solve([[2, 1, 0]])
    assert error.value.diagnostics["projected"] == 0
    assert "reference_depth_m" not in error.value.diagnostics


def test_one_close_return_blocks_dense_rear_wall() -> None:
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        solve([[2, 0, 0]] + [[6, 0.01 * i, 0] for i in range(-16, 17)])
    assert error.value.diagnostics["supported"] == 1
    assert error.value.retry_hint is None


def test_gap_in_foreground_does_not_select_wall() -> None:
    wall = [[6, 0.01 * i, 0] for i in range(-8, 9)]
    panel = [[2, 0.2, z] for z in (-0.05, 0, 0.05)]
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        solve(wall + panel)
    assert error.value.diagnostics["nearer_points"] == 3


def test_high_resolution_click_above_cabinet_rejects_wall_without_snapping_to_cabinet():
    cal = calibration(width=1280, height=720, K=[[600, 0, 639.5], [0, 600, 359.5], [0, 0, 1]])
    wall = [[3.8, 0.01 * i, 0] for i in range(-6, 7)]
    cabinet = [[2.5, y, -0.11] for y in (-0.01, 0, 0.01)]  # 26 px below click
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        resolve_visual_goal((0.5, 0.5), (1280, 720), cal, np.eye(4),
                            np.asarray(wall + cabinet), lambda *_: True, lambda *_: True)
    assert error.value.diagnostics["nearer_points"] == 3
    goal = resolve_visual_goal((0.5, 0.5 + 26 / 719), (1280, 720), cal, np.eye(4),
                               np.asarray(wall + cabinet), lambda *_: True, lambda *_: True)
    assert goal.target_distance == pytest.approx(2.5)


def _flat_floor() -> np.ndarray:
    return np.array([[i / 10, j / 10, 0.0] for i in range(-14, 15) for j in range(-14, 15)])


def test_floor_requires_distributed_consistent_evidence_and_default_height() -> None:
    pose = np.eye(4)
    pose[2, 3] = 0.3
    cal = calibration(ground_z_base=0.0)
    floor = _flat_floor()
    assert local_floor_z(floor, pose, cal) == pytest.approx(0)
    assert local_floor_z(floor, pose, calibration()) is None
    assert local_floor_z(floor[floor[:, 1] > 0], pose, cal) is None
    assert local_floor_z(np.repeat(floor[::70], 100, axis=0), pose, cal) is None
    floor[floor[:, 1] > 0, 2] = -0.14
    assert local_floor_z(floor, pose, cal) is None
    pose[2, 3] = 0.12
    assert local_floor_z(_flat_floor(), pose, cal) is None


def test_floor_click_requires_explicit_reselection_and_path_checks() -> None:
    pose = np.eye(4)
    pose[2, 3] = 0.3
    cal = calibration(width=640, height=360, ground_z_base=0.0,
                      K=[[400, 0, 319.5], [0, 400, 179.5], [0, 0, 1]])
    floor = np.vstack((_flat_floor(), [[5, y, 0] for y in (-0.01, 0, 0.01)]))
    panel = [[2, y, z] for y in (-0.015, 0.015) for z in (0.26, 0.30)]
    cloud = np.vstack((floor, panel))
    click = (0.5, 203.5 / 359)
    for data in (floor, cloud):
        with pytest.raises(VisualGoalError, match="no_target_surface") as error:
            resolve_visual_goal(click, (640, 360), cal, pose, data,
                                lambda *_: pytest.fail("no automatic goal"), lambda *_: False)
        assert error.value.diagnostics["supported"] == 0
        if data is floor:
            assert error.value.retry_hint is None
    hint = error.value.retry_hint
    assert hint is not None and hint[1] < click[1]
    args = (hint, (640, 360), cal, pose, cloud)
    with pytest.raises(VisualGoalError, match="observation_pose_not_free"):
        resolve_visual_goal(*args, lambda *_: False, lambda *_: True)
    with pytest.raises(VisualGoalError, match="observation_pose_unreachable"):
        resolve_visual_goal(*args, lambda *_: True, lambda *_: False)
    goal = resolve_visual_goal(*args, lambda *_: True, lambda *_: True)
    assert goal.target_distance == pytest.approx(2, abs=0.01)


def _regional_goal(offsets: list[tuple[float, float, float]]) -> VisualGoal:
    cal = calibration(width=640, height=360,
                      K=[[400, 0, 319.5], [0, 400, 179.5], [0, 0, 1]])
    points = np.asarray([[z, -u * z / 400, -v * z / 400] for u, v, z in offsets])
    return resolve_visual_goal((0.5, 0.5), (640, 360), cal, np.eye(4),
                               points, lambda *_: True, lambda *_: True)


def test_sparse_panel_needs_a_seed_and_surrounding_same_layer() -> None:
    panel = [(u, v, 2.0) for u in (-14, 14) for v in (-14, 14)]
    seed = [(0, 0, 2.0)]
    assert _regional_goal(seed + panel).target_distance == pytest.approx(2)
    for invalid in (seed + panel[:3] * 3, seed + [(u, v, 4.0) for u, v, _ in panel],
                    seed + panel + [(21, 0, 1.5)], seed + [(0, 18, 2.0)] * 6):
        with pytest.raises(VisualGoalError, match="no_target_surface"):
            _regional_goal(invalid)


def test_vetoed_wall_suggests_only_verified_foreground_for_manual_reselection() -> None:
    wall = [(0, 0, 3.8), (1, 0, 3.8), (-1, 0, 3.8)]
    panel = [(u, v, 2.0) for u in (-4, 4) for v in (7, 14)]
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        _regional_goal(wall + panel)
    assert error.value.diagnostics["nearer_points"] == 4
    hint = error.value.retry_hint
    assert hint is not None and 0.51 < hint[1] < 0.55
    with pytest.raises(VisualGoalError) as occluded:
        _regional_goal(wall + panel + [(0, 0, 1.0)])
    assert occluded.value.retry_hint is None


def test_near_equal_clearance_prefers_approach_facing_the_target() -> None:
    points = np.array([[2.7, 0, 0], [2.7, 0.01, 0], [2.7, -0.01, 0]])
    goal = resolve_visual_goal(
        (0.5, 0.5), (100, 100), calibration(), np.eye(4), points,
        lambda *_: True, lambda *_: True,
        view_clearance=lambda x, y, *_: 0.2 if abs(y) < 0.01 else 0.35,
    )
    assert goal.observation_pose == pytest.approx((1.7, 0, 0))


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


def test_screened_views_do_not_hide_fourth_reachable_view() -> None:
    checked = []

    def reachable(x: float, y: float) -> bool:
        checked.append((x, y))
        return len(checked) == 4

    result = resolve_visual_goal(
        (0.5, 0.5), (100, 100), calibration(), np.eye(4),
        np.array([[2.7, y, 0] for y in (0, 0.01, -0.01)]),
        lambda *_: True, reachable, view_clearance=lambda *_: 0.35,
    )
    assert len(checked) == 4 and result.observation_pose[:2] == checked[-1]


def test_repeated_returns_do_not_exhaust_reselection_trials() -> None:
    # Eight repeated near hits must not consume all the candidate slots.
    wall = [(0, 0, 4.0)] * 3
    clutter = [(0, -10, 2.0)] * 8
    panel = [(u, v, 2.0) for u in (-4, 4) for v in (20, 27)]
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        _regional_goal(wall + clutter + panel)
    hint = error.value.retry_hint
    assert hint is not None and hint[1] > 0.54


def test_same_depth_but_spatially_isolated_points_do_not_suggest_a_surface() -> None:
    wall = [(0, 0, 10.0)] * 3
    # These four foreground returns are close in pixels but over 15 cm apart in 3-D.
    panel = [(u, v, 8.0) for u in (-4, 4) for v in (-7, -15)]
    with pytest.raises(VisualGoalError, match="no_target_surface") as error:
        _regional_goal(wall + panel)
    assert error.value.retry_hint is None


def _panel_goal(points: list[list[float]]) -> VisualGoal:
    cal = calibration(width=640, height=360,
                      K=[[400, 0, 319.5], [0, 400, 179.5], [0, 0, 1]])
    cloud = np.array(points)
    return resolve_visual_goal((0.5, 0.5), (640, 360), cal, np.eye(4), cloud,
                               lambda *_: True, lambda *_: True, previous_cloud=cloud.copy())


def test_front_panel_fills_small_central_gap_only_with_surrounding_cluster() -> None:
    # A sparse front face with a central hole; no measured center pixel.
    panel = [[2.0, y, z] for y in (-0.10, 0, 0.10) for z in (-0.10, 0, 0.10) if y or z]
    panel.append([2.0, 0.06, 0])
    assert _panel_goal(panel).target_distance == pytest.approx(2, abs=0.01)
    # The floor projects 60 pixels below this centered click and cannot veto the panel.
    assert _panel_goal(panel + [[2, 0, -0.3]]).target_distance == pytest.approx(2, abs=0.01)
    for invalid in (panel[:2] * 5, panel + [[1.3, 0, 0]], panel + [[3.9, 0, 0]] * 6):
        with pytest.raises(VisualGoalError, match="no_target_surface"):
            _panel_goal(invalid)


def test_front_surface_prefers_supported_near_layer_over_interior_returns() -> None:
    near = [[2.0, y, z] for y in (-0.05, 0.05) for z in (-0.05, 0.05)]
    inside = [[2.12, y, z] for y in (-0.05, 0, 0.05) for z in (-0.05, 0, 0.05)]
    assert _panel_goal(near + inside).target_odom[0] == pytest.approx(2.0)


def test_panel_floor_click_cannot_be_overruled_by_foreground() -> None:
    cal = calibration(width=640, height=360,
                      K=[[400, 0, 319.5], [0, 400, 179.5], [0, 0, 1]])
    cloud = np.array([[4, 0, -0.3]] + [
        [2, y, z] for y in (-0.10, -0.04, 0.04, 0.10) for z in (-0.17, -0.12, -0.08)
    ])
    with pytest.raises(VisualGoalError, match="no_target_surface"):
        resolve_visual_goal((0.5, 209.5 / 359), (640, 360), cal, np.eye(4), cloud,
                            lambda *_: True, lambda *_: True, previous_cloud=cloud.copy())


@pytest.mark.parametrize("mm, outliers, allowed", [
    (55, 2, True), (56, 1, False), (50, 3, False), (46, 0, False), (45, 0, True),
])
def test_stationary_panel_needs_ninety_percent_core(mm: int, outliers: int, allowed: bool) -> None:
    from dimos.navigation.nx_visual_goal import stationary_view_limit

    checks = dict(map_samples=2, scan_windows=2, scan_panel_cells=20, scan_anchors=1,
                  scan_panel_residual_mm=mm, scan_panel_outliers=outliers)
    assert stationary_view_limit(1.0, checks) == (1.60 if allowed else 1.25)


@pytest.mark.parametrize("near_target", [True, False])
def test_dense_panel_only_tries_extra_rays_for_near_target_hits(near_target: bool) -> None:
    cloud = np.array([[1.48, y, z] for y in np.arange(-.12, .13, .025)
                      for z in np.arange(-.12, .13, .04)])
    checks: dict[str, int] = {"scan_windows": 2, "map_samples": 2}
    tested: list[tuple[float, float]] = []

    def check(x: float, y: float, tx: float, ty: float) -> float | None:
        assert x == y == 0
        assert np.any(np.all(cloud[:, :2] == (tx, ty), axis=1))
        tested.append((tx, ty))
        if len(tested) == 5:
            return .4
        key = "sight_near_target" if near_target else "sight_unknown"
        checks[key] = checks.get(key, 0) + 1
        return None

    def solve_panel() -> VisualGoal:
        return resolve_visual_goal(
            (.5, .5), (100, 100), calibration(), np.eye(4), cloud, lambda *_: True,
            lambda *_: pytest.fail("stationary check must not plan motion"),
            view_clearance=check, previous_cloud=cloud.copy(), check_stationary=True,
            scans=(cloud, cloud.copy()), diagnostics=checks,
        )

    if near_target:
        assert solve_panel().stationary
        assert len(set(tested)) == 5 and 5 <= checks["scan_anchors"] <= 8
    else:
        with pytest.raises(VisualGoalError, match="observation_pose_not_free"):
            solve_panel()
        assert len(tested) == 1


def test_nonplanar_click_suggests_a_measured_reclick_without_dispatching(monkeypatch):
    from dimos.navigation import nx_visual_goal as vg

    cloud = np.array([[1.5, y, z] for y in np.arange(-.15, .16, .03)
                      for z in np.arange(-.12, .30, .03)])
    cloud = np.vstack((cloud, [1.425, 0., -.09]))
    calls = []
    original = vg.project_points

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(vg, "project_points", counted)
    with pytest.raises(VisualGoalError) as rejected:
        resolve_visual_goal(
            (.5, .5), (100, 100), calibration(), np.eye(4), cloud, lambda *_: pytest.fail("footprint"),
            lambda *_: pytest.fail("A*"), previous_cloud=cloud.copy(), scans=(cloud.copy(), cloud.copy()),
            check_stationary=True,
        )
    assert rejected.value.diagnostics["scan_nonplanar"] == 1
    assert rejected.value.retry_hint and rejected.value.retry_hint[1] < .5
    assert len(calls) == 4
