#!/usr/bin/env python3
# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from threading import Event
from typing import Any

import numpy as np
import pytest
from shapely.geometry import box

from dimos.core.global_config import global_config
from dimos.msgs.geometry_msgs import Pose, PoseStamped, Vector3
from dimos.msgs.nav_msgs import CostValues, OccupancyGrid, Path
import dimos.navigation.replanning_a_star.global_planner as planning
from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner
from dimos.navigation.replanning_a_star.local_planner import LocalPlanner
from dimos.navigation.replanning_a_star.navigation_map import NavigationMap
from dimos.navigation.replanning_a_star.path_clearance import PathClearance, known_free_path


def test_path_clearance_treats_occupied_path_mask_as_obstacle_ahead() -> None:
    grid = np.zeros((30, 30), dtype=np.int8)
    grid[15, 8:23] = CostValues.OCCUPIED

    origin = Pose()
    origin.position.x = -1.5
    origin.position.y = -1.5
    origin.orientation.w = 1.0
    costmap = OccupancyGrid(grid=grid, resolution=0.1, origin=origin)
    path = Path(
        poses=[
            PoseStamped(position=(-1.0, 0.0, 0.0), frame_id="world"),
            PoseStamped(position=(1.0, 0.0, 0.0), frame_id="world"),
        ]
    )
    clearance = PathClearance(global_config, path)
    clearance.update_costmap(costmap)

    assert clearance.is_obstacle_ahead()


def test_known_free_route_rejects_unknown_shortcut_and_new_unknown() -> None:
    grid = np.zeros((60, 80), dtype=np.int8)
    grid[20:40, 35:45] = CostValues.UNKNOWN
    costmap = OccupancyGrid(grid=grid, resolution=0.1)
    planner = GlobalPlanner(global_config)
    planner._navigation_map.update(costmap)
    planner._known_free_only = True
    start, goal = Vector3(1.0, 3.0, 0), Vector3(6.5, 3.0, 0)
    path = planner._find_wide_path(goal, start)
    assert path is not None
    assert known_free_path(costmap, path, global_config.robot_rotation_diameter / 2)
    shortcut = Path(poses=[PoseStamped(position=start), PoseStamped(position=goal)])
    assert not known_free_path(costmap, shortcut, global_config.robot_rotation_diameter / 2)
    clearance = PathClearance(global_config, path, known_free_only=True)
    clearance.update_costmap(costmap)
    assert not clearance.is_obstacle_ahead()
    point = costmap.world_to_grid(path.poses[len(path.poses) // 2].position)
    costmap.grid[int(point.y), int(point.x)] = CostValues.UNKNOWN
    assert clearance.is_obstacle_ahead()


def test_known_free_path_rejects_mismatched_frame() -> None:
    costmap = OccupancyGrid(grid=np.zeros((30, 30), dtype=np.int8), resolution=0.1, frame_id="map")
    path = Path(frame_id="other", poses=[PoseStamped(position=(1, 1, 0))])
    assert not known_free_path(costmap, path, 0.3)


def _point(x: float, y: float) -> PoseStamped:
    return PoseStamped(position=(x, y, 0.0), frame_id="world")


def _open_grid() -> OccupancyGrid:
    return OccupancyGrid(grid=np.zeros((100, 100), dtype=np.int8), resolution=0.05, frame_id="world")


def test_safe_goal_substitution_stays_within_geometric_arrival_tolerance(monkeypatch: Any) -> None:
    planner = GlobalPlanner(global_config)
    planner.handle_global_costmap(_open_grid())
    distances = []

    def no_nearby_free_goal(*args, **kwargs):
        distances.append(kwargs["max_search_distance"])

    monkeypatch.setattr(planning, "find_safe_goal", no_nearby_free_goal)
    assert planner._find_safe_goal(Vector3(2, 2, 0)) is None
    assert distances == [planner._goal_tolerance]


@pytest.mark.parametrize("reason", ["obstacle_found", "error", "stuck_or_deviation"])
def test_stop_on_blockage_is_scoped_to_one_goal(monkeypatch, reason):
    planner = GlobalPlanner(global_config)
    monkeypatch.setattr(planner, "_plan_path", lambda: True)
    replans = []
    monkeypatch.setattr(planner, "_replan_normal_path", lambda: replans.append(True))
    goal = _point(3, 2)
    assert planner.handle_goal_request(goal, stop_on_blocked=True)
    if reason == "stuck_or_deviation":
        planner._replan_path(expected_goal=goal)
    else:
        planner._on_stopped_navigating(reason)
        planner._handle_stop_message(reason, expected_goal=goal)
    assert planner._current_goal is None and not planner.is_goal_reached()
    assert planner.get_blocked_reason() == reason and not replans
    replacement = _point(2, 3)
    assert planner.handle_goal_request(replacement)
    planner._replan_path(expected_goal=goal)
    assert not replans and planner.get_blocked_reason() == ""
    planner._replan_path(expected_goal=replacement)
    assert replans == [True]


def test_segment_cancel_cannot_erase_blocked_event_or_convert_it_to_arrival(monkeypatch):
    planner = GlobalPlanner(global_config)
    monkeypatch.setattr(planner, "_plan_path", lambda: True)
    assert planner.handle_goal_request(_point(3, 2), stop_on_blocked=True)
    planner._on_stopped_navigating("obstacle_found")
    planner._on_stopped_navigating("arrived")
    planner.cancel_goal(arrived=True)
    assert not planner.is_goal_reached() and planner.get_blocked_reason() == "obstacle_found"


def test_survey_radius_covers_adjacent_cells_on_approach_tracking_and_arrival(monkeypatch):
    planner = GlobalPlanner(global_config)
    grid = _open_grid()
    path = Path(frame_id="world", poses=[_point(2, 2), _point(3, 2)])
    planner.handle_global_costmap(grid)
    planner.handle_odom(_point(2, 2))
    calls = []
    monkeypatch.setattr(planner, "_find_wide_path", lambda *_: path)
    monkeypatch.setattr(planning, "smooth_resample_path", lambda *_: path)
    monkeypatch.setattr(planner._local_planner, "start_planning", lambda *a, **kw: calls.append(kw))
    # The side cell is outside the default footprint but inside the operator's measurement.
    grid.grid[56, 50] = CostValues.UNKNOWN
    assert known_free_path(grid, path, global_config.robot_rotation_diameter / 2)
    assert not planner.handle_goal_request(_point(3, 2), True, footprint_radius_m=0.9)
    assert not calls
    grid.grid[56, 50] = CostValues.FREE
    assert planner.handle_goal_request(_point(3, 2), True, footprint_radius_m=0.9)
    assert calls[0]["footprint_radius_m"] == 0.9
    clearance = PathClearance(global_config, path, footprint_radius_m=0.9, known_free_only=True)
    clearance.update_costmap(grid)
    assert clearance.tracking_clear(_point(2, 2), (3, 2))
    grid.grid[56, 60] = CostValues.UNKNOWN
    assert clearance.is_obstacle_ahead()
    assert not clearance.tracking_clear(_point(2, 2), (3, 2))
    planner.handle_odom(_point(3, 2))
    planner.cancel_goal(arrived=True)
    assert not planner.is_goal_reached()
    assert planner.handle_goal_request(_point(3, 2), True, footprint_radius_m=0.01)
    assert calls[-1]["footprint_radius_m"] == global_config.robot_rotation_diameter / 2


@pytest.mark.parametrize("radius", [True, -1.0, float("inf"), float("nan"), "1"])
def test_invalid_footprint_cannot_override_planner_default(radius):
    planner = GlobalPlanner(global_config)
    with pytest.raises(ValueError):
        planner.handle_goal_request(_point(3, 2), True, footprint_radius_m=radius)
    assert planner._current_goal is None


def test_footprint_larger_than_map_rejects_route_without_allocating_huge_kernel():
    grid = _open_grid()
    assert planning.known_free_blocked(grid, 1e300).all()
    assert not known_free_path(grid, Path(frame_id="world", poses=[_point(2, 2)]), 1e300)
    planner = GlobalPlanner(global_config)
    with pytest.raises(ValueError):
        planner.handle_goal_request(_point(2, 2), footprint_radius_m=0.9)


def test_known_free_path_includes_connection_to_first_waypoint(monkeypatch: Any) -> None:
    planner = GlobalPlanner(global_config)
    grid = _open_grid()
    grid.grid[40, 40] = CostValues.UNKNOWN
    planner.handle_global_costmap(grid)
    planner.handle_odom(_point(1, 2))
    path = Path(frame_id="world", poses=[_point(3, 2), _point(4, 2)])
    monkeypatch.setattr(planner, "_find_wide_path", lambda *_: path)
    monkeypatch.setattr(planning, "smooth_resample_path", lambda *_: path)
    calls = []
    monkeypatch.setattr(planner._local_planner, "start_planning", lambda *a, **kw: calls.append(kw))
    assert not planner.handle_goal_request(_point(4, 2), known_free_only=True)
    assert not calls
    grid.grid[40, 40] = CostValues.FREE
    boundary = [(1, 3), (2, 3), (2, 4), (1, 4)]
    assert planner.handle_goal_request(_point(4, 2), True, boundary)
    assert calls[0]["forbidden"].equals(box(1, 3, 2, 4))
    assert len(path.poses) == 2


@pytest.mark.parametrize("fault", ["none", "unknown", "forbidden", "old_map", "old_pose", "far"])
def test_strict_arrival_checks_the_last_pose_even_on_monitor_shortcut(fault: str) -> None:
    planner = GlobalPlanner(global_config)
    grid = _open_grid()
    planner.handle_odom(_point(2, 2))
    planner.handle_global_costmap(grid)
    planner._current_goal = _point(3 if fault == "far" else 2, 2)
    planner._known_free_only = True
    if fault == "unknown":
        grid.grid[40, 40] = CostValues.UNKNOWN
    if fault == "forbidden":
        planner._forbidden_polygon = box(2, 2, 3, 3)
    if fault == "old_map":
        planner._map_received -= 4
    if fault == "old_pose":
        planner._odom_received -= 1
    planner.cancel_goal(arrived=True)
    assert planner.is_goal_reached() is (fault == "none")


@pytest.mark.parametrize("fault", ["unknown", "inside", "touch", "frame", "nan"])
def test_local_clearance_rechecks_actual_segment(fault: str) -> None:
    grid = _open_grid()
    path = Path(frame_id="world", poses=[_point(1, 1), _point(3, 1)])
    clearance = PathClearance(global_config, path, True, box(1.5, 2, 2.5, 3))
    clearance.update_costmap(grid)
    assert clearance.tracking_clear(_point(1, 1), (3.0, 1.0))
    start = _point(1, 2 if fault == "touch" else 1)
    if fault == "unknown":
        grid.grid[20, 40] = CostValues.UNKNOWN
    elif fault == "inside":
        assert not clearance.tracking_clear(_point(2, 2.5))
        return
    elif fault == "frame":
        start.frame_id = "other"
    elif fault == "nan":
        start.position.x = float("nan")
    assert not clearance.tracking_clear(start, (3.0, start.position.y))


@pytest.mark.parametrize("blocked", [True, False])
def test_aligned_first_point_tracks_last_and_cannot_cut_a_corner(blocked: bool) -> None:
    grid = _open_grid()
    nav_map = NavigationMap(global_config)
    nav_map.update(grid)
    local = LocalPlanner(global_config, nav_map, 0.2)
    start = _point(1, 1)
    # Both edges avoid the box, but the 0.5 m lookahead chord passes through it.
    path = Path(frame_id="world", poses=[start, _point(1.25, 1), _point(1.25, 2)])
    forbidden = box(1.08, 1.08, 1.18, 1.18) if blocked else None
    local.handle_odom(start)
    stopped: list[str] = []
    commands = []
    ready = Event()
    local.stopped_navigating.subscribe(lambda reason: (stopped.append(reason), ready.set()))
    local.cmd_vel.subscribe(lambda cmd: (commands.append(cmd), ready.set()) if cmd.linear.x else None)
    try:
        local.start_planning(path, known_free_only=True, forbidden=forbidden)
        assert ready.wait(2)
        if blocked:
            assert stopped == ["obstacle_found"] and not commands
        else:
            assert commands and not stopped
    finally:
        local.stop_planning()


def test_known_free_route_ends_at_continuous_goal(monkeypatch: Any) -> None:
    planner = GlobalPlanner(global_config)
    planner.handle_global_costmap(_open_grid())
    planner.handle_odom(_point(1.4, 2.0))
    routes = []
    monkeypatch.setattr(planner._local_planner, "start_planning", lambda path, **kw: routes.append(path))
    goal = _point(1.683645, 3.086125)
    assert planner.handle_goal_request(goal, known_free_only=True)
    assert routes[0].poses[-1].position.x == pytest.approx(goal.position.x)
    assert routes[0].poses[-1].position.y == pytest.approx(goal.position.y)


@pytest.mark.parametrize("update", ["settle", "cancel", "unknown", "stale", "far"])
def test_arrival_recheck_never_resumes_motion(monkeypatch: Any, update: str) -> None:
    planner = GlobalPlanner(global_config)
    grid = _open_grid()
    planner.handle_global_costmap(grid)
    goal = _point(2, 2)
    planner._current_goal = goal
    planner._known_free_only = True
    planner.handle_odom(_point(2, 1.787))
    waits = []

    def poll(delay: float) -> bool:
        waits.append(delay)
        if update == "cancel":
            planner.cancel_goal()
        elif update != "far":
            planner.handle_odom(_point(2, 1.804))
            if update == "unknown":
                grid.grid[40, 40] = CostValues.UNKNOWN
            if update == "stale":
                planner._map_received -= 4
        return False

    monkeypatch.setattr(planner._stop_planner, "wait", poll)
    monkeypatch.setattr(planner._local_planner, "start_planning", lambda *_: pytest.fail("motion"))
    planner._recheck_stopped_arrival(goal)
    if update == "unknown":
        planner.handle_global_costmap(_open_grid())
    planner._handle_stop_message("arrived", expected_goal=goal)
    assert planner.is_goal_reached() is (update == "settle")
    assert 1 <= len(waits) <= 5
    assert planner.get_blocked_reason() == {
        "stale": "arrival_map_stale", "unknown": "arrival_footprint_not_free", "far": "arrival_distance",
    }.get(update, "")


@pytest.mark.parametrize("fault", [
    "behind", "current", "goal", "unknown", "forbidden", "drift", "frame", "missing", "nan",
])
def test_final_turn_checks_live_pose_to_goal_instead_of_traversed_path(fault: str) -> None:
    grid = _open_grid()
    goal = _point(3.0, 2.0)
    path = Path(frame_id="world", poses=[_point(1, 2), goal])
    forbidden = box(2.90, 1.98, 2.93, 2.02) if fault == "forbidden" else None
    clearance = PathClearance(global_config, path, True, forbidden)
    clearance.update_costmap(grid)
    odom = _point(2.86, 2.0)
    grid.grid[40, 20] = CostValues.OCCUPIED
    assert clearance.is_obstacle_ahead()  # Still blocks translation on the old path.
    if fault == "current":
        grid.grid[40, 57] = CostValues.OCCUPIED
    if fault == "goal":
        grid.grid[40, 60] = CostValues.OCCUPIED
    if fault == "unknown":
        grid.grid[40, 59] = CostValues.UNKNOWN
    if fault == "drift":
        odom.position.x = 2.79
    if fault == "frame":
        odom.frame_id = "other"
    if fault == "nan":
        odom.position.x = float("nan")
    reason = clearance.final_rotation_blockage(None if fault == "missing" else odom, 0.2)
    assert (reason is None) == (fault == "behind")
    if fault == "forbidden":
        assert reason == "rotation_goal_segment"


@pytest.mark.parametrize("blocked", [False, True])
def test_final_turn_local_loop_checks_new_obstacles(blocked: bool) -> None:
    grid = _open_grid()
    grid.grid[40, 20] = CostValues.OCCUPIED
    if blocked:
        grid.grid[40, 60] = CostValues.OCCUPIED
    nav_map = NavigationMap(global_config)
    nav_map.update(grid)
    local = LocalPlanner(global_config, nav_map, 0.2)
    path = Path(frame_id="world", poses=[_point(1, 2), _point(3, 2)])
    local.handle_odom(_point(3, 2))
    ready = Event()
    stopped: list[str] = []
    commands = []
    local.stopped_navigating.subscribe(lambda reason: (stopped.append(reason), ready.set()))
    local.cmd_vel.subscribe(lambda cmd: commands.append(cmd) if cmd.linear.x or cmd.angular.z else None)
    try:
        local.start_planning(path, known_free_only=True)
        assert ready.wait(2)
        assert stopped == (["obstacle_found"] if blocked else ["arrived"])
        assert not commands
    finally:
        local.stop_planning()
