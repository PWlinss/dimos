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

import logging
import os
import time
import math

from dimos_lcm.std_msgs import Bool, String
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.global_config import GlobalConfig, global_config
from dimos.core.module import Module
from dimos.core.stream import In, Out
from dimos.msgs.geometry_msgs import PointStamped, PoseStamped, Twist
from dimos.msgs.nav_msgs import OccupancyGrid, Path
from dimos.navigation.base import NavigationInterface, NavigationState
from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner


class ReplanningAStarPlanner(Module, NavigationInterface):
    odom: In[PoseStamped]  # TODO: Use TF.
    global_costmap: In[OccupancyGrid]
    goal_request: In[PoseStamped]
    clicked_point: In[PointStamped]
    target: In[PoseStamped]

    goal_reached: Out[Bool]
    navigation_state: Out[String]  # TODO: set it
    cmd_vel: Out[Twist]
    path: Out[Path]
    navigation_costmap: Out[OccupancyGrid]

    _planner: GlobalPlanner
    _global_config: GlobalConfig
    _last_velocity_state: str = ""

    def __init__(self, cfg: GlobalConfig = global_config) -> None:
        super().__init__()
        self._global_config = cfg
        self._planner = GlobalPlanner(self._global_config)

    @rpc
    def start(self) -> None:
        super().start()

        self._disposables.add(Disposable(self.odom.subscribe(self._planner.handle_odom)))
        self._disposables.add(
            Disposable(self.global_costmap.subscribe(self._planner.handle_global_costmap))
        )
        self._disposables.add(
            Disposable(self.goal_request.subscribe(self._planner.handle_goal_request))
        )
        self._disposables.add(Disposable(self.target.subscribe(self._planner.handle_goal_request)))

        self._disposables.add(
            Disposable(
                self.clicked_point.subscribe(
                    lambda pt: self._planner.handle_goal_request(pt.to_pose_stamped())
                )
            )
        )

        self._disposables.add(self._planner.path.subscribe(self.path.publish))

        self._disposables.add(self._planner.cmd_vel.subscribe(self._publish_cmd_vel))

        self._disposables.add(self._planner.goal_reached.subscribe(self.goal_reached.publish))

        if "DEBUG_NAVIGATION" in os.environ:
            self._disposables.add(
                self._planner.navigation_costmap.subscribe(self.navigation_costmap.publish)
            )

        self._planner.start()

    def _publish_cmd_vel(self, cmd: Twist) -> None:
        with self._planner._lock:
            strict = self._planner._known_free_only
            if not self._global_config.planner_require_fresh_inputs and not strict:
                self.cmd_vel.publish(cmd)
                return
            now = time.monotonic()
            odom = self._planner._current_odom
            try:
                grid = self._planner._navigation_map.binary_costmap
            except ValueError:
                grid = None
            fresh = (
                odom is not None
                and grid is not None
                and bool(odom.frame_id)
                and odom.frame_id == grid.frame_id
                and (not strict or (self._planner._current_goal is not None
                     and self._planner._current_goal.frame_id == grid.frame_id))
                and 0 <= now - self._planner._odom_received <= 0.75
                and 0 <= now - self._planner._map_received <= 3.0
            )
            forbidden = getattr(self._planner, "_forbidden_polygon", None) if strict else None
            if fresh and forbidden is not None:
                from shapely.geometry import Point
                yaw = odom.orientation.to_euler().z
                x, y = odom.position.x, odom.position.y
                vx = math.cos(yaw) * cmd.linear.x - math.sin(yaw) * cmd.linear.y
                vy = math.sin(yaw) * cmd.linear.x + math.cos(yaw) * cmd.linear.y
                fresh = (all(math.isfinite(v) for v in (x, y, vx, vy, yaw))
                         and forbidden.distance(Point(x, y)) > 2 * math.hypot(vx, vy))
            # A logged publish is not an acknowledgement from the ROS relay or Go2.
            state = ("suppressed" if not fresh else "translate" if cmd.linear.x or cmd.linear.y
                     else "rotate" if cmd.angular.z else "zero")
            if state != self._last_velocity_state:
                self._last_velocity_state = state
                logging.getLogger(__name__).info(
                    "Planner velocity output=%s requested_yaw=%.3f odom_age=%.3f map_age=%.3f",
                    state, cmd.angular.z, now - self._planner._odom_received, now - self._planner._map_received,
                )
            self.cmd_vel.publish(cmd if fresh else Twist())

    @rpc
    def stop(self) -> None:
        self.cancel_goal()
        self._planner.stop()

        super().stop()

    @rpc
    def set_goal(
        self, goal: PoseStamped, known_free_only: bool = False,
        forbidden_boundary=None, footprint_radius_m: float | None = None,
        stop_on_blocked: bool = False,
    ) -> bool:
        return self._planner.handle_goal_request(
            goal, known_free_only=known_free_only, forbidden_boundary=forbidden_boundary,
            footprint_radius_m=footprint_radius_m, stop_on_blocked=stop_on_blocked,
        )

    @rpc
    def get_blocked_reason(self) -> str:
        return self._planner.get_blocked_reason()

    @rpc
    def set_direct_goal(self, goal: PoseStamped) -> bool:
        return self._planner.handle_direct_goal(goal)

    @rpc
    def get_direct_goal_result(self) -> str:
        return self._planner.get_direct_goal_result()

    @rpc
    def get_state(self) -> NavigationState:
        return self._planner.get_state()

    @rpc
    def is_goal_reached(self) -> bool:
        return self._planner.is_goal_reached()

    @rpc
    def cancel_goal(self) -> bool:
        self._planner.cancel_goal()
        return True


replanning_a_star_planner = ReplanningAStarPlanner.blueprint

__all__ = ["ReplanningAStarPlanner", "replanning_a_star_planner"]
