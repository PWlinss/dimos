# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Offline tests for the runtime geometry bridge and the real A* implementation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dimos.core.module import ModuleBase
from dimos.msgs.geometry_msgs import Pose, Transform, Vector3
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.navigation.nx_visual_goal_module import NxVisualGoalModule


NOW = 1000.0
POINTS = np.array([[2.0, 0.0, 0.0], [2.01, 0.01, 0.0], [1.99, -0.01, 0.0]])


class FakeTF:
    def __init__(self):
        self.image_tf = Transform(frame_id="odom", child_frame_id="base_link", ts=NOW)
        self.current_tf = Transform(frame_id="odom", child_frame_id="base_link", ts=NOW)
        self.requests = []

    def get(self, parent, child, timestamp=None, tolerance=None):
        self.requests.append((parent, child, timestamp, tolerance))
        return self.current_tf if timestamp is None else self.image_tf


@pytest.fixture
def module_and_pose(monkeypatch, tmp_path):
    # The real module methods are exercised without starting RPC, TF, or streams.
    monkeypatch.setattr(ModuleBase, "__init__", lambda self: None)
    monkeypatch.setattr("dimos.navigation.nx_visual_goal_module.time.time", lambda: NOW)
    monkeypatch.delenv("DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M", raising=False)
    monkeypatch.delenv("DIMOS_NX_VISUAL_STANDOFF_M", raising=False)
    calibration = {
        "verified": True,
        "model": "pinhole",
        "width": 100,
        "height": 100,
        "K": [[100, 0, 49.5], [0, 100, 49.5], [0, 0, 1]],
        "D": [],
        "base_from_optical": [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
        "ground_z_base": -0.3,
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration), encoding="utf-8")
    monkeypatch.setenv("DIMOS_NX_VISUAL_CALIBRATION", str(path))
    module = NxVisualGoalModule()
    module._tf = FakeTF()
    module._on_map(SimpleNamespace(frame_id="odom", ts=NOW, as_numpy=lambda: (POINTS, None)))
    module._on_costmap(
        OccupancyGrid(
            grid=np.zeros((80, 80), dtype=np.int8),
            resolution=0.1,
            origin=Pose(-2, -2, 0),
            frame_id="odom",
            ts=NOW,
        )
    )
    pose = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "frame_id": "odom", "ts": NOW}
    return module, pose, calibration, path


def locate(module, pose):
    return module.locate_visual_goal("observation-1", 0.5, 0.5, NOW, 100, 100, pose)


def test_verified_geometry_and_astar_path(module_and_pose):
    module, pose, _, _ = module_and_pose
    result = locate(module, pose)
    assert result["ok"]
    assert result["x"] == pytest.approx(1.0, abs=0.03)
    assert result["y"] == pytest.approx(0.0, abs=0.03)
    assert result["frame_id"] == "odom"
    assert module._tf.requests[0] == ("odom", "base_link", NOW, 0.1)


def test_unverified_calibration_rejected(module_and_pose):
    module, pose, calibration, path = module_and_pose
    calibration["verified"] = False
    path.write_text(json.dumps(calibration), encoding="utf-8")
    assert locate(module, pose)["reason"] == "calibration_unverified"


def test_stale_tf_and_map_rejected(module_and_pose):
    module, pose, _, _ = module_and_pose
    module._tf.image_tf.ts = NOW - 0.11
    assert locate(module, pose)["reason"] == "image_time_tf_unavailable"
    module._tf.image_tf.ts = NOW
    module._tf.current_tf.ts = NOW - 0.6
    assert locate(module, pose)["reason"] == "current_tf_unavailable"
    module._tf.current_tf.ts = NOW
    module._map.ts = NOW - 3.1
    assert locate(module, pose)["reason"] == "map_stale"
    module._map.ts = NOW
    module._costmap.ts = NOW - 3.1
    assert locate(module, pose)["reason"] == "map_stale"


@pytest.mark.parametrize("age", [8.0, 10.996])
def test_projection_expired_before_tf_lookup(module_and_pose, age):
    module, pose, _, _ = module_and_pose
    result = module.locate_visual_goal("old", 0.5, 0.5, NOW - age, 100, 100, pose)
    assert result["reason"] == "projection_frame_expired"
    assert result["timing"]["image_age_s"] == age and not module._tf.requests


@pytest.mark.parametrize("delay,reason", [(3.1, "map_stale"), (8.0, "projection_frame_expired")])
def test_expiry_during_path_check_never_returns_a_goal(module_and_pose, monkeypatch, delay, reason):
    from dimos.navigation import nx_visual_goal_module as runtime

    module, pose, _, _ = module_and_pose
    resolve = runtime.resolve_visual_goal

    def delayed(*args, **kwargs):
        goal = resolve(*args, **kwargs)
        monkeypatch.setattr(runtime.time, "time", lambda: NOW + delay)
        return goal

    monkeypatch.setattr(runtime, "resolve_visual_goal", delayed)
    result = locate(module, pose)
    assert not result["ok"] and result["reason"] == reason and "x" not in result


def test_changed_pose_rejected(module_and_pose):
    module, pose, _, _ = module_and_pose
    module._tf.current_tf.translation = Vector3(0.11, 0, 0)
    assert locate(module, pose)["reason"] == "observation_pose_changed"


def test_blocked_goal_and_disconnected_path(module_and_pose):
    module, pose, _, _ = module_and_pose
    module._costmap.grid[20, 30] = 100  # target observation point (1, 0)
    blocked = locate(module, pose)
    assert blocked["reason"] == "observation_pose_not_free"
    assert blocked["view_checks"]["footprint_blocked"] > 0
    assert blocked["view_checks"]["path_checks"] == 0 and "depth_support" not in blocked
    module._costmap.grid[:] = 0
    module._costmap.grid[:, 25] = -1  # unknown wall x=0.5 separates free start and goal
    disconnected = locate(module, pose)
    assert disconnected["reason"] == "observation_pose_unreachable"
    assert disconnected["view_checks"]["path_checks"] == 1


def test_alternate_view_stays_in_front_and_does_not_shrink_standoff(module_and_pose: tuple) -> None:
    module, pose, _, _ = module_and_pose
    module._costmap.grid[20, 30] = 100
    assert locate(module, pose)["reason"] == "observation_pose_not_free"
    row = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True)
    assert row["footprint_radius_m"] >= 0.35
    assert row["ok"] and 1.0 - 1e-6 <= row["standoff"] <= 1.25 + 1e-6
    assert abs(row["y"]) > 0.35 and 0 < row["x"] < 2
    assert abs(row["yaw"]) <= np.pi / 6 + 1e-6
    module._costmap.grid[:, 25] = -1
    assert not module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True)["ok"]


@pytest.mark.parametrize("occupancy", [100, -1])
def test_alternate_view_cannot_look_through_barrier(module_and_pose: tuple, occupancy: int) -> None:
    module, pose, _, _ = module_and_pose
    module._costmap.grid[:, 36] = occupancy
    result = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True)
    assert result["reason"] == "observation_pose_not_free" and not result["ok"]
    checks = result["view_checks"]
    key = "sight_unknown" if occupancy < 0 else "sight_occupied"
    assert checks[key] == checks["sight_blocked"] > 0
    assert checks["astar_calls"] == 0


def test_floor_only_has_explicit_failure(module_and_pose):
    module, pose, _, _ = module_and_pose
    module._map.as_numpy = lambda: (np.array([[2, 0, -0.3]] * 3), None)
    assert locate(module, pose)["reason"] == "no_target_surface"

def test_floor_hint_is_an_rpc_rejection_and_reselection_rechecks_map(module_and_pose: tuple) -> None:
    module, pose, calibration, path = module_and_pose
    calibration.update(width=640, height=360, ground_z_base=0.0,
                       K=[[400, 0, 319.5], [0, 400, 179.5], [0, 0, 1]])
    path.write_text(json.dumps(calibration), encoding="utf-8")
    floor = [[i / 10, j / 10, -0.3] for i in range(-14, 15) for j in range(-14, 15)]
    panel = [[2, y, z] for y in (-0.015, 0.015) for z in (-0.04, 0)]
    cloud = np.array(floor + panel + [[5, 0, -0.3]])
    module._map.as_numpy = lambda: (cloud, None)
    result = module.locate_visual_goal("drawer", 0.5, 203.5 / 359, NOW, 640, 360, pose)
    assert not result["ok"] and "target_odom" not in result
    assert result["depth_support"]["supported"] == 0
    assert result["timing"]["map_minus_image_s"] == pytest.approx(module._map.ts - NOW)
    u, v = json.loads(json.dumps(result))["retry_hint"]
    assert module.locate_visual_goal("drawer", u, v, NOW, 640, 360, pose)["ok"]
    module._costmap.grid[:, 25] = -1
    blocked = module.locate_visual_goal("drawer", u, v, NOW, 640, 360, pose)
    assert blocked["reason"] == "observation_pose_unreachable"


def test_cache_status_and_recovery(module_and_pose):
    module, pose, _, _ = module_and_pose
    module._map.ts = NOW - 4
    failed = locate(module, pose)
    assert failed['reason'] == 'map_stale' and failed['cloud_age'] == 4
    assert failed['costmap_age'] == 0
    module._on_map(SimpleNamespace(frame_id='odom', ts=NOW, as_numpy=lambda: (POINTS, None)))
    status = module.get_geometry_status()
    assert status['cloud']['updates'] == 2 and status['cloud']['age'] == 0
    assert locate(module, pose)['ok']

def test_map_callback_between_clock_reads_is_not_falsely_stale(module_and_pose, monkeypatch):
    module, pose, _, _ = module_and_pose
    calls = 0
    def clock():
        nonlocal calls
        calls += 1
        if calls == 1:
            module._on_map(SimpleNamespace(
                frame_id='odom', ts=NOW + 0.05, as_numpy=lambda: (POINTS, None)
            ))
            return NOW
        return NOW + 0.1
    monkeypatch.setattr('dimos.navigation.nx_visual_goal_module.time.time', clock)
    assert locate(module, pose)['ok']


def test_frontier_viewpoints_are_known_clear_and_reachable(module_and_pose):
    module, _, _, _ = module_and_pose
    module._costmap.grid[:, 55:] = -1
    result = module.frontier_candidates(0.0, 0.0)
    assert result["ok"] and result["candidates"]
    for point in result["candidates"]:
        cell = module._costmap.world_to_grid(Vector3(point["x"], point["y"], 0))
        assert module._costmap.grid[int(cell.y), int(cell.x)] == 0
        # Prefer extra clearance inside the known region beyond the footprint.
        assert point["x"] <= 2.85
    module._costmap.ts = NOW - 10
    assert not module.frontier_candidates(0.0, 0.0)["ok"]


def test_frontier_large_map_is_bounded_and_uses_reachable_space(module_and_pose):
    module, _, _, _ = module_and_pose
    module._costmap = OccupancyGrid(
        grid=np.zeros((1000, 1000), dtype=np.int8), resolution=0.05,
        origin=Pose(-25, -25, 0), frame_id="odom", ts=NOW,
    )
    module._costmap.grid[:, 650:] = -1
    result = module.frontier_candidates(0, 0)
    assert result["ok"] and result["candidates"]
    assert all(point["x"] < 7.5 for point in result["candidates"])


def test_pit_fallback_samples_known_free_and_progresses_past_first_page(module_and_pose):
    module, _, _, _ = module_and_pose
    module._costmap = OccupancyGrid(
        grid=np.zeros((400, 400), dtype=np.int8), resolution=0.1,
        origin=Pose(-20, -20, 0), frame_id="odom", ts=NOW,
    )
    assert module.frontier_candidates(0, 0)["candidates"] == []
    first = module.frontier_candidates(0, 0, True, [])
    assert first["ok"] and len(first["candidates"]) == 10
    excluded = [[p["x"], p["y"]] for p in first["candidates"]]
    second = module.frontier_candidates(0, 0, True, excluded)
    assert second["ok"] and len(second["candidates"]) == 10
    assert all([p["x"], p["y"]] not in excluded for p in second["candidates"])
    for point in first["candidates"] + second["candidates"]:
        cell = module._costmap.world_to_grid(Vector3(point["x"], point["y"], 0))
        assert module._costmap.grid[int(cell.y), int(cell.x)] == 0


def test_pit_frontier_uses_strict_planner_clearance(module_and_pose):
    from dimos.mapping.occupancy.path_resampling import smooth_resample_path
    from dimos.msgs.geometry_msgs import PoseStamped
    from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner
    from dimos.navigation.replanning_a_star.path_clearance import known_free_path

    module, _, _, _ = module_and_pose
    module._costmap.grid[:, 55:] = -1
    result = module.frontier_candidates(0, 0, pit_patrol=True)
    assert result["ok"] and result["candidates"]
    planner = GlobalPlanner(module._global_config)
    planner._navigation_map.update(module._costmap)
    planner._known_free_only = True
    for candidate in result["candidates"]:
        goal = Vector3(candidate["x"], candidate["y"], 0)
        path = planner._find_wide_path(goal, Vector3(0, 0, 0))
        assert path is not None
        smoothed = smooth_resample_path(path, PoseStamped(position=goal), 0.1)
        assert known_free_path(module._costmap, smoothed, module._global_config.robot_rotation_diameter / 2)


@pytest.mark.parametrize("case", ["blocked", "disconnected", "budget"])
def test_path_screening_and_budget(module_and_pose: tuple, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    module, pose, _, _ = module_and_pose
    if case == "blocked":
        module._costmap.grid[20, 20] = 100
    elif case == "disconnected":
        # Leave a full footprint on both sides of the separating wall.
        module._map.as_numpy = lambda: (POINTS + [1.5, 0, 0], None)
        module._costmap.grid[:, 31] = -1
    calls = []
    monkeypatch.setattr("dimos.navigation.nx_visual_goal_module.min_cost_astar",
                        lambda *a, **kw: calls.append(a))
    result = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True)
    assert not result["ok"] and result["reason"] == "observation_pose_unreachable"
    checks = result["view_checks"]
    assert checks["start_blocked"] == int(case == "blocked")
    assert checks["astar_calls"] == len(calls) == (3 if case == "budget" else 0)
    if case == "budget":
        assert checks["astar_skipped"] == checks["path_checks"] - 3 > 0
    elif case == "disconnected":
        assert checks["disconnected"] == checks["path_checks"] > 0


def _drawer_maps(module: NxVisualGoalModule, current: np.ndarray, prior: np.ndarray) -> None:
    module._on_map(SimpleNamespace(frame_id="odom", ts=NOW - 0.7, as_numpy=lambda: (prior, None)))
    module._on_map(SimpleNamespace(frame_id="odom", ts=NOW, as_numpy=lambda: (current, None)))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "stale", "frame", "jump", "wall", "ok"])
def test_panel_temporal_guard_before_planning(module_and_pose: tuple, fault: str) -> None:
    module, pose, _, _ = module_and_pose
    if fault != "missing":
        current = POINTS + [3.53, 0, 0] if fault == "wall" else POINTS
        prior = POINTS + [0.32, 0, 0] if fault == "jump" else current.copy()
        _drawer_maps(module, current, prior)
        if fault == "duplicate":
            module._previous_map.ts = NOW
        if fault == "stale":
            module._previous_map.ts = NOW - 4
        if fault == "frame":
            module._previous_map.frame_id = "map"
    row = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True, True)
    assert row["ok"] is (fault == "ok")
    if fault == "ok":
        assert row["view_checks"]["map_samples"] == 2 and not row["stationary"]
    elif fault == "jump":
        assert row["reason"] == "no_target_surface"
        assert row["depth_support"]["surface_shift_m"] == pytest.approx(0.32)
    elif fault == "wall":
        assert row["reason"] == "visual_range" and "view_checks" not in row
    else:
        assert row["reason"] == "surface_history_unavailable"


@pytest.mark.parametrize("fault", ["too_close", "occupied", "unknown", "blocked_start", "ok"])
def test_validate_current_standoff_requires_clear_view(module_and_pose: tuple, fault: str) -> None:
    module, pose, _, _ = module_and_pose
    panel = POINTS - [1.1 if fault == "too_close" else 0.85, 0, 0]
    _drawer_maps(module, panel, panel.copy())
    if fault in ("occupied", "unknown"):
        module._costmap.grid[:, 28] = -1 if fault == "unknown" else 100
    if fault == "blocked_start":
        module._costmap.grid[20, 20] = 100
    row = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True, True)
    if fault == "ok":
        assert row["ok"] and row["stationary"] and row["x"] == row["y"] == 0
        assert row["view_checks"]["astar_calls"] == 0
    else:
        assert not row["ok"] and not row.get("stationary")


def test_occupied_near_target_is_diagnosed_without_ignoring_barrier(module_and_pose: tuple) -> None:
    module, pose, _, _ = module_and_pose
    _drawer_maps(module, POINTS, POINTS.copy())
    module._costmap.grid[:, 37] = 100
    row = module.locate_visual_goal("drawer", 0.5, 0.5, NOW, 100, 100, pose, True, True)
    assert row["reason"] == "observation_pose_not_free"
    assert row["view_checks"]["sight_near_target"] > 0
    assert row["view_checks"]["astar_calls"] == 0


def _panel_scans(module: NxVisualGoalModule, fault: str, distance: float = 2.0) -> None:
    face = np.array([[distance, y, z] for y in np.arange(-.12, .13, .04)
                     for z in np.arange(-.12, .13, .04)])
    for i in range(10):
        stamp = NOW - 0.9 + i * 0.09
        cloud = face.copy()
        if fault == "foreground":
            cloud = np.vstack((cloud, [1.45, 0.10, 0]))
        elif fault == "single":
            cloud = np.vstack((cloud + [0.8, 0, 0], [2., 0, 0]))
        elif fault == "motion" and i >= 5:
            cloud[:, 0] += .21
        elif fault == "line":
            cloud[:, 1] = 0
        elif fault == "repeated":
            cloud[:] = [2., 0, 0]
        elif fault == "stale":
            stamp -= 3
        elif fault == "future":
            stamp += 3
        elif fault == "duplicate":
            stamp = NOW
        frame = "other" if fault == "frame" else "odom"
        module._on_scan(SimpleNamespace(ts=stamp, frame_id=frame, as_numpy=lambda c=cloud: (c, None)))


@pytest.mark.parametrize("fault", [
    "ok", "foreground", "motion", "line", "repeated", "single", "stale", "future", "frame",
    "duplicate", "map_conflict", "map_shift", "occupied", "unknown", "margin", "far_block", "blocked_start",
])
def test_registered_scan_face_requires_fresh_agreement_and_safe_route(
    module_and_pose: tuple, fault: str,
) -> None:
    module, pose, _, _ = module_and_pose
    # Background returns at the exact pixel. Both maps have sparse support
    # around it but neither alone can establish the target face.
    cloud = np.array([[2., -.09, .04], [2., .09, .04], [2., .02, -.08],
                      [5.9, 0., 0.], [5.9, .01, .01], [5.9, .02, .01]])
    if fault in ("occupied", "margin", "unknown", "far_block"):
        # Provide map support for several distinct rays on one broad panel.
        cloud = np.vstack((cloud, [[2., y, z] for y in (-.10, 0, .10) for z in (-.06, .06)]))
    if fault == "map_conflict":
        cloud = np.vstack((cloud, [1.3, .02, 0.]))
    prior = cloud + [.4, 0, 0] if fault == "map_shift" else cloud.copy()
    _drawer_maps(module, cloud, prior)
    _panel_scans(module, fault)
    if fault in ("occupied", "unknown", "margin", "far_block"):
        column = 35 if fault == "far_block" else 38
        module._costmap.grid[:, column] = {"occupied": 100, "unknown": -1, "margin": 53, "far_block": 100}[fault]
    if fault == "blocked_start":
        module._costmap.grid[20, 20] = 100
    row = module.locate_visual_goal("drawer", .5, .5, NOW, 100, 100, pose, True, True)
    assert row["ok"] == (fault == "ok"), row
    if fault == "ok":
        assert row["view_checks"]["scan_panel_cells"] >= 12
        assert row["view_checks"]["scan_windows"] == 2
        assert row["view_checks"]["astar_calls"] == 1
        assert row["target_odom"][0] == pytest.approx(2.)
        assert row["standoff"] == pytest.approx(1.50)
        assert row["view_checks"]["view_offset_deg"] == 0
    if fault in ("occupied", "margin", "unknown", "far_block"):
        checks = row["view_checks"]
        assert row["reason"] == "observation_pose_not_free"
        assert checks["astar_calls"] == 0 and checks["path_checks"] == 0
        blocked = checks["sight_blocked"]
        assert blocked > 0 and blocked + checks["footprint_blocked"] == 10
        if fault == "far_block":
            assert checks["sight_near_target"] == 0 and checks["scan_anchor_checks"] == 1
        elif fault == "unknown":
            assert checks["sight_unknown"] == blocked and checks["scan_anchor_checks"] == 1
        else:
            assert checks["sight_near_target"] == blocked
            assert 1 < checks["scan_anchor_checks"] <= 8
    if fault in ("stale", "future", "frame", "duplicate"):
        assert module._scan_windows(NOW, NOW) is None


def test_scan_buffer_bounded_and_skipped_for_non_front_requests(module_and_pose: tuple) -> None:
    module, pose, _, _ = module_and_pose
    for _ in range(4):
        _panel_scans(module, "foreground")
    assert len(module._scans) == 24
    row = module.locate_visual_goal("ordinary", .5, .5, NOW, 100, 100, pose, True)
    assert row["ok"] and "scan_windows" not in row["view_checks"]


@pytest.mark.parametrize("barrier", [0, 100, -1, 53])
def test_near_panel_stays_put_even_when_view_is_blocked(module_and_pose: tuple, barrier: int) -> None:
    module, pose, _, _ = module_and_pose
    cloud = np.array([[1.48, y, z] for y in (-.10, 0, .10) for z in (-.06, .06)])
    _drawer_maps(module, cloud, cloud.copy())
    _panel_scans(module, "ok", 1.48)
    module._costmap.grid[:, 32] = barrier
    row = module.locate_visual_goal("drawer", .5, .5, NOW, 100, 100, pose, True, True)
    checks = row["view_checks"]
    assert checks["astar_calls"] == 0 and checks["stationary_checks"] >= 1
    if barrier:
        assert row["reason"] == "observation_pose_not_free"
        assert checks["sight_blocked"] == checks["stationary_checks"]
    else:
        assert row["ok"] and row["stationary"] and row["x"] == row["y"] == 0


def test_front_view_rejects_side_only_route_without_changing_normal_search() -> None:
    from dimos.navigation.nx_visual_goal import VisualGoalError, _view_from_surface

    def side_only(x: float, y: float, tx: float, ty: float) -> float | None:
        return .4 if abs(y) > .42 else None

    args = (np.array([2.69, 0, 0]), 77, np.eye(4), 1.0, lambda *_: True, lambda *_: True, side_only)
    with pytest.raises(VisualGoalError, match="observation_pose_not_free"):
        _view_from_surface(*args, front=True, verified_panel=True)
    assert abs(_view_from_surface(*args, front=False, verified_panel=False).observation_pose[1]) > .42


@pytest.mark.parametrize("fault", [
    "ok", "occupied", "unknown", "no_support", "foreground", "old_cost", "far", "other_algo",
])
def test_height_cost_near_panel_requires_four_positive_floor_samples(module_and_pose, monkeypatch, fault):
    module, pose, _, _ = module_and_pose
    monkeypatch.setenv("DIMOS_NX_COSTMAP_ALGO", "simple" if fault == "other_algo" else "height_cost")
    monkeypatch.setattr("dimos.navigation.nx_visual_goal_module.local_floor_z", lambda *_: -.3)
    floor = np.array([[x, y, -.30] for x in (1.25, 1.30, 1.35) for y in (-.12, -.06, 0, .06, .12)])
    panel = np.array([[1.48, y, z] for y in np.arange(-.12, .13, .04)
                      for z in np.arange(-.12, .13, .04)])
    cloud = np.vstack((panel, floor))
    second = panel if fault == "no_support" else cloud.copy()
    if fault == "foreground":
        second = np.vstack((second, floor + [0, 0, .15]))
    _drawer_maps(module, cloud, cloud.copy())
    monkeypatch.setattr(module, "_scan_windows", lambda *_: (cloud, second))
    grid = np.zeros((100, 100), dtype=np.int8)
    grid[:, 64 if fault == "far" else 66] = {"occupied": 100, "unknown": -1}.get(fault, 75)
    module._on_costmap(OccupancyGrid(
        grid=grid.copy(), resolution=.05, origin=Pose(-2, -2, 0), frame_id="odom",
        ts=NOW - .2 if fault == "old_cost" else NOW,
    ))
    row = module.locate_visual_goal("drawer", .5, .5, NOW, 100, 100, pose, True, True)
    assert row["ok"] == (fault == "ok"), row
    assert np.array_equal(module._costmap.grid, grid)
    if fault == "ok":
        assert row["stationary"] and row["view_checks"]["floor_gradient_samples"] > 0
        assert row["view_checks"]["astar_calls"] == 0
    else:
        assert row["reason"] == "observation_pose_not_free"


@pytest.mark.parametrize("protrusion, accepted", [(0.050, True), (0.060, False)])
def test_drawer_panel_limits_single_protrusion(
    module_and_pose: tuple, monkeypatch: pytest.MonkeyPatch, protrusion: float, accepted: bool,
) -> None:
    module, pose, _, _ = module_and_pose
    cloud = np.array([[1.48, y, z] for y in np.arange(-.12, .13, .04)
                      for z in np.arange(-.12, .13, .04)])
    cloud = np.vstack((cloud, [1.48 - protrusion, 0, 0]))
    _drawer_maps(module, cloud, cloud.copy())
    monkeypatch.setattr(module, "_scan_windows", lambda *_: (cloud, cloud.copy()))
    row = module.locate_visual_goal("drawer", .5, .5, NOW, 100, 100, pose, True, True)
    assert row["ok"] == accepted, row
    if accepted:
        assert row["stationary"] and row["view_checks"]["astar_calls"] == 0
        assert row["target_odom"][0] == pytest.approx(1.48)
        assert row["view_checks"]["scan_panel_outliers"] == 1
        assert 45 < row["view_checks"]["scan_panel_residual_mm"] <= 55
    else:
        assert row["reason"] == "no_target_surface"
        assert row["depth_support"]["scan_nonplanar"] == 1


@pytest.mark.parametrize("cost", [-1, 100, 60])
def test_blocked_start_explains_why_reselecting_the_target_cannot_help(module_and_pose, cost):
    module, pose, _, _ = module_and_pose
    module._costmap.grid[20, 20] = cost
    result = module.locate_visual_goal("drawer", .5, .5, NOW, 100, 100, pose, True)
    checks = result["view_checks"]
    assert not result["ok"] and checks["start_blocked"] == 1 and checks["astar_calls"] == 0
    assert checks["start_unknown_cells"] == int(cost == -1)
    assert checks["start_cost_cells"] == int(cost > 0)
    assert checks["start_outside_cells"] == 0
