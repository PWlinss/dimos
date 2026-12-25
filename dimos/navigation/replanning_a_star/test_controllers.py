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
import pytest

from dimos.core.global_config import GlobalConfig
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.navigation.replanning_a_star.controllers import PController
from dimos.navigation.replanning_a_star.local_planner import LocalPlanner
from dimos.navigation.replanning_a_star.navigation_map import NavigationMap


def test_local_planner_passes_configured_speed_and_velocity_floors() -> None:
    config = GlobalConfig(
        planner_robot_speed=0.4,
        planner_min_linear_velocity=0.4,
        planner_min_angular_velocity=0.55,
        planner_max_angular_velocity=0.55,
    )
    planner = LocalPlanner(config, NavigationMap(config), goal_tolerance=0.2)

    assert planner._speed == pytest.approx(0.4)
    assert getattr(planner._controller, "_speed") == pytest.approx(0.4)
    assert getattr(planner._controller, "_min_linear_velocity") == pytest.approx(0.4)
    assert getattr(planner._controller, "_min_angular_velocity") == pytest.approx(0.55)
    assert getattr(planner._controller, "_max_angular_velocity") == pytest.approx(0.55)


def test_p_controller_uses_configured_linear_and_angular_outputs() -> None:
    controller = PController(
        GlobalConfig(),
        speed=0.4,
        control_frequency=10,
        min_linear_velocity=0.4,
        min_angular_velocity=0.55,
        max_angular_velocity=0.55,
    )
    odom = PoseStamped(position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0))

    forward = controller.advance(np.array([1.0, 0.0]), odom)
    assert forward.linear.x == pytest.approx(0.4)
    assert forward.angular.z == pytest.approx(0.0)

    minimum_turn = controller.rotate(0.1)
    assert minimum_turn.angular.z == pytest.approx(0.55)

    maximum_turn = controller.rotate(2.0)
    assert maximum_turn.angular.z == pytest.approx(0.55)


def test_local_planner_defaults_remain_unchanged() -> None:
    config = GlobalConfig()
    planner = LocalPlanner(config, NavigationMap(config), goal_tolerance=0.2)

    assert planner._speed == pytest.approx(0.55)
    assert getattr(planner._controller, "_min_linear_velocity") == pytest.approx(0.2)
    assert getattr(planner._controller, "_min_angular_velocity") == pytest.approx(0.2)
    assert getattr(planner._controller, "_max_angular_velocity") == pytest.approx(0.55)


def test_proportional_tracking_preserves_stationary_turn_floor() -> None:
    controller = PController(
        GlobalConfig(planner_proportional_tracking=True),
        speed=0.4,
        control_frequency=10,
        min_angular_velocity=1.2,
        max_angular_velocity=1.2,
    )
    odom = PoseStamped(position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0))
    for angle in (np.deg2rad(5), np.deg2rad(-5)):
        command = controller.advance(np.array([np.cos(angle), np.sin(angle)]), odom)
        assert command.linear.x > 0
        assert command.angular.z == pytest.approx(0.5 * angle)
    assert controller.rotate(0.1).angular.z == pytest.approx(1.2)
    turning = controller.advance(np.array([-1.0, 0.0]), odom)
    assert turning.linear.x == 0
    assert abs(turning.angular.z) == pytest.approx(1.2)


def test_final_heading_precision_and_speed() -> None:
    import math
    from dimos.msgs.nav_msgs import Path

    config = GlobalConfig(planner_final_orientation_tolerance=math.radians(8),
                          planner_final_rotation_speed_cap=0.35,
                          planner_robot_speed=0.5, planner_min_linear_velocity=0.4,
                          planner_min_angular_velocity=1.2, planner_max_angular_velocity=1.2)
    planner = LocalPlanner(config, NavigationMap(config), goal_tolerance=0.2)
    planner._path = Path(poses=[PoseStamped(orientation=(0, 0, 0, 1))])
    def odom(yaw: float) -> PoseStamped:
        return PoseStamped(orientation=(0, 0, math.sin(yaw / 2), math.cos(yaw / 2)))
    planner._current_odom = odom(math.radians(15))
    assert abs(planner._compute_final_rotation().angular.z) == pytest.approx(0.35)
    assert planner._state != "arrived"
    planner._current_odom = odom(math.radians(7))
    assert planner._compute_final_rotation().angular.z == 0
    assert planner._state == "arrived"
    assert planner._orientation_tolerance == 0.35
    controller = planner._controller
    assert controller.advance(np.array([1.0, 0.0]), odom(0)).linear.x == pytest.approx(0.5)
    assert controller.advance(np.array([1.0, 0.0]), odom(0.5)).linear.x < 0.5


def test_strict_heading_waits_for_distinct_settled_odom_before_arrival() -> None:
    from dimos.msgs.nav_msgs import Path

    config = GlobalConfig(planner_final_orientation_tolerance=np.deg2rad(8))
    planner = LocalPlanner(config, NavigationMap(config), goal_tolerance=0.2)
    planner._path = Path(poses=[PoseStamped(orientation=(0, 0, 0, 1))])
    planner._require_settled_heading = True
    planner._state = "final_rotation"
    for stamp, degrees in [(1., 7), (1., 7), (1.1, 9.62), (1.2, 6), (1.4, 3), (1.55, 3.5)]:
        half = np.deg2rad(degrees) / 2
        planner._current_odom = PoseStamped(ts=stamp, orientation=(0, 0, np.sin(half), np.cos(half)))
        cmd = planner._compute_final_rotation()
        assert (cmd.angular.z == 0) == (degrees < 8)
        assert (planner._state == "arrived") == (stamp == 1.55)
