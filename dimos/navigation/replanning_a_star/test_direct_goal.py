# Copyright 2025 Dimensional Inc.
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

import time

import numpy as np

from dimos.core.global_config import GlobalConfig
from dimos.msgs.geometry_msgs import Pose, PoseStamped
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner


def pose(x=0.0, y=0.0, yaw=0.0):
    return PoseStamped(
        frame_id="world",
        position=(x, y, 0.0),
        orientation=(0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)),
    )


def test_direct_rejects_blocked_unknown_and_stale_map():
    planner = GlobalPlanner(GlobalConfig())
    planner.handle_odom(pose())
    grid = OccupancyGrid(
        np.zeros((100, 100), dtype=np.int8), resolution=0.05, origin=Pose(position=(-2, -2, 0))
    )
    planner.handle_global_costmap(grid)
    goal = pose(0.5)
    assert planner._direct_safe(goal)
    grid.grid[40, 45] = 100
    assert not planner._direct_safe(goal)
    grid.grid[40, 45] = -1
    assert not planner._direct_safe(goal)
    grid.grid[40, 45] = 0
    grid.ts -= 4
    assert not planner._direct_safe(goal)
    grid.ts = time.time()
    planner._map_received -= 4
    assert not planner._direct_safe(goal)


def test_direct_runs_then_stops_on_new_obstacle():
    planner = GlobalPlanner(GlobalConfig())
    planner.start()
    planner.handle_odom(pose())
    grid = OccupancyGrid(
        np.zeros((100, 100), dtype=np.int8), resolution=0.05, origin=Pose(position=(-2, -2, 0))
    )
    planner.handle_global_costmap(grid)
    commands = []
    planner.cmd_vel.subscribe(commands.append)
    assert planner.handle_direct_goal(pose(0.5))
    time.sleep(0.15)
    assert any(c.linear.x > 0 for c in commands)
    grid.grid[40, 45] = 100
    time.sleep(0.3)
    assert commands[-1].linear.x == 0
    assert not planner.is_goal_reached()
    planner.stop()


def test_direct_simulated_forward_and_in_place_yaw_arrive():
    planner = GlobalPlanner(GlobalConfig())
    planner.start()
    grid = OccupancyGrid(
        np.zeros((100, 100), dtype=np.int8), resolution=0.05, origin=Pose(position=(-2, -2, 0))
    )
    planner.handle_global_costmap(grid)
    current = [0.0, 0.0, 0.0]
    planner.handle_odom(pose())

    def integrate(cmd):
        current[0] += cmd.linear.x * np.cos(current[2]) * 0.1
        current[1] += cmd.linear.x * np.sin(current[2]) * 0.1
        current[2] += cmd.angular.z * 0.1
        planner.handle_odom(pose(*current))
        grid.ts = time.time()
        planner.handle_global_costmap(grid)

    planner.cmd_vel.subscribe(integrate)
    assert planner.handle_direct_goal(pose(0.10))
    deadline = time.monotonic() + 3
    while planner.get_direct_goal_result() == "running" and time.monotonic() < deadline:
        time.sleep(0.03)
    assert planner.get_direct_goal_result() == "arrived"
    assert planner.is_goal_reached()
    assert abs(current[0] - 0.10) < 0.06
    before = current[:2]
    assert planner.handle_direct_goal(pose(current[0], current[1], 0.3))
    deadline = time.monotonic() + 3
    while planner.get_direct_goal_result() == "running" and time.monotonic() < deadline:
        time.sleep(0.03)
    assert planner.get_direct_goal_result() == "arrived"
    assert planner.is_goal_reached()
    assert current[:2] == before
    assert abs(current[2] - 0.3) < 0.08
    planner.stop()


def test_direct_rejects_too_small_and_stops_after_cancel():
    planner = GlobalPlanner(GlobalConfig())
    planner.start()
    planner.handle_odom(pose())
    grid = OccupancyGrid(
        np.zeros((100, 100), dtype=np.int8), resolution=0.05, origin=Pose(position=(-2, -2, 0))
    )
    planner.handle_global_costmap(grid)
    assert not planner.handle_direct_goal(pose(0.09))
    assert not planner.handle_direct_goal(pose(yaw=0.1))
    assert not planner.handle_direct_goal(pose(yaw=np.pi))
    commands = []
    planner.cmd_vel.subscribe(lambda command: commands.append(command.linear.x))
    assert planner.handle_direct_goal(pose(0.5))
    time.sleep(0.15)
    planner.cancel_goal()
    assert planner.get_direct_goal_result() == "idle"
    count = len(commands)
    time.sleep(0.2)
    assert all(value == 0 for value in commands[count:])
    planner.stop()


def test_direct_rejects_busy_and_stale_normal_callbacks_do_not_interrupt():
    planner = GlobalPlanner(GlobalConfig())
    planner.start()
    planner.handle_odom(pose())
    grid = OccupancyGrid(
        np.zeros((100, 100), dtype=np.int8), resolution=0.05, origin=Pose(position=(-2, -2, 0))
    )
    planner.handle_global_costmap(grid)
    planner._current_goal = pose(1)
    assert not planner.handle_direct_goal(pose(0.5))
    assert planner._current_goal.x == 1
    planner._current_goal = None
    assert not planner.handle_direct_goal(pose(2.1))
    assert planner.handle_direct_goal(pose(0.5))
    assert planner.get_direct_goal_result() == "running"
    planner._handle_stop_message("arrived")
    planner._replan_path()
    assert planner.get_direct_goal_result() == "running"
    grid.grid[40, 45] = 100
    deadline = time.monotonic() + 1
    while planner.get_direct_goal_result() == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert planner.get_direct_goal_result() == "obstacle_found"
    planner.stop()


def test_replan_near_goal_requires_nx_final_heading(monkeypatch):
    planner = GlobalPlanner(GlobalConfig(planner_final_orientation_tolerance=np.deg2rad(8)))
    planner._current_goal = pose()
    planner._current_odom = pose(yaw=np.deg2rad(15))
    actions = []

    def plan():
        actions.append("plan")
        return True

    monkeypatch.setattr(planner, "_plan_path", plan)
    monkeypatch.setattr(planner, "cancel_goal", lambda **kwargs: actions.append(kwargs))
    planner._replan_normal_path()
    assert actions == ["plan"]
    planner._current_odom = pose(yaw=np.deg2rad(7))
    planner._replan_normal_path()
    assert actions[-1] == {"arrived": True}
    planner._global_config.planner_final_orientation_tolerance = None
    planner._current_odom = pose(yaw=np.deg2rad(15))
    planner._replan_normal_path()
    assert actions[-1] == {"arrived": True}


def test_normal_replan_is_not_idle_or_arrived_at_loose_tolerance(monkeypatch):
    planner = GlobalPlanner(GlobalConfig())
    planner._current_odom = pose()
    planner._current_goal = pose(0.274)
    assert planner.get_state().value == "planning"
    called = []

    def plan():
        called.append(planner.get_state().value)
        return True

    monkeypatch.setattr(planner, "_plan_path", plan)
    planner._replan_normal_path()
    assert called == ["planning"]
    assert not planner.is_goal_reached()
    old_goal = planner._current_goal
    planner._current_goal = pose(1.0)
    planner._handle_stop_message("arrived", expected_goal=old_goal)
    assert planner.get_state().value == "planning"
    assert not planner.is_goal_reached()
