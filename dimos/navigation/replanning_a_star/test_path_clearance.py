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

import numpy as np

from dimos.core.global_config import global_config
from dimos.msgs.geometry_msgs import Pose
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.nav_msgs import CostValues, OccupancyGrid, Path
from dimos.navigation.replanning_a_star.path_clearance import PathClearance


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
    from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner
    from dimos.navigation.replanning_a_star.path_clearance import known_free_path
    from dimos.msgs.geometry_msgs import Vector3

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
    from dimos.navigation.replanning_a_star.path_clearance import known_free_path

    costmap = OccupancyGrid(grid=np.zeros((30, 30), dtype=np.int8), resolution=0.1, frame_id="map")
    path = Path(frame_id="other", poses=[PoseStamped(position=(1, 1, 0))])
    assert not known_free_path(costmap, path, 0.3)
