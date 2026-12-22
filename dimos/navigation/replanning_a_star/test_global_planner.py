# Copyright 2025-2026 Dimensional Inc.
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

from types import SimpleNamespace

import numpy as np
import pytest

from dimos.msgs.geometry_msgs import Pose, Vector3
from dimos.msgs.nav_msgs import CostValues, OccupancyGrid
from dimos.navigation.replanning_a_star.global_planner import _clear_start_footprint
from dimos.navigation.replanning_a_star.global_planner import _should_check_position_stuck
from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner


def test_clear_start_footprint_frees_robot_cell_without_erasing_remote_obstacles() -> None:
    grid = np.zeros((21, 21), dtype=np.int8)
    grid[10, 10] = CostValues.OCCUPIED
    grid[10, 11] = CostValues.OCCUPIED
    grid[2, 2] = CostValues.OCCUPIED

    origin = Pose()
    origin.position.x = -1.0
    origin.position.y = -1.0
    origin.orientation.w = 1.0
    costmap = OccupancyGrid(grid=grid, resolution=0.1, origin=origin)

    _clear_start_footprint(costmap, Vector3(0.0, 0.0, 0.0), radius=0.16)

    assert costmap.grid[10, 10] == CostValues.FREE
    assert costmap.grid[10, 11] == CostValues.FREE
    assert costmap.grid[2, 2] == CostValues.OCCUPIED


@pytest.mark.parametrize("wide,known,first,expected", [
    (True, False, True, [1.6]), (True, False, False, [1.6, 1.1]),
    (False, False, True, [1.1]), (True, True, True, [1.1]),
])
def test_wide_route_preference_preserves_known_free_mode(
    monkeypatch: pytest.MonkeyPatch, wide: bool, known: bool, first: bool, expected: list[float],
) -> None:
    widths = []
    grid = OccupancyGrid(grid=np.zeros((40, 40), dtype=np.int8), resolution=0.1, origin=Pose(-2, -2, 0))
    planner = SimpleNamespace(
        _global_config=SimpleNamespace(planner_prefer_wide_paths=wide, robot_rotation_diameter=0.6),
        _navigation_map=SimpleNamespace(binary_costmap=grid,
                                        make_gradient_costmap=lambda size: widths.append(size) or grid),
        _known_free_only=known, _forbidden_polygon=None, _footprint_radius_m=0.3,
    )
    monkeypatch.setattr("dimos.navigation.replanning_a_star.global_planner.min_cost_astar",
                        lambda *_: SimpleNamespace(poses=[1]) if first or len(widths) == 2 else None)
    assert GlobalPlanner._find_wide_path(planner, Vector3(0.5, 0, 0), Vector3(0, 0, 0))
    assert widths == expected


def test_position_stuck_check_only_applies_while_following_path() -> None:
    assert not _should_check_position_stuck("initial_rotation")
    assert _should_check_position_stuck("path_following")
    assert not _should_check_position_stuck("final_rotation")
    assert not _should_check_position_stuck("idle")
