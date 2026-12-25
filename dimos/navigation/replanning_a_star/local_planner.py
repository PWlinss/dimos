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

from collections.abc import Callable
import math
import os
from threading import Event, RLock, Thread
import time
import traceback
from typing import Literal, TypeAlias

import numpy as np
from reactivex import Subject
from shapely.geometry import Polygon

from dimos.core.global_config import GlobalConfig
from dimos.core.resource import Resource
from dimos.msgs.geometry_msgs import Twist, Vector3
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.nav_msgs import OccupancyGrid, Path
from dimos.navigation.base import NavigationState
from dimos.navigation.replanning_a_star.controllers import Controller, PController
from dimos.navigation.replanning_a_star.navigation_map import NavigationMap
from dimos.navigation.replanning_a_star.path_clearance import PathClearance
from dimos.navigation.replanning_a_star.path_distancer import PathDistancer
from dimos.utils.logging_config import setup_logger
from dimos.utils.trigonometry import angle_diff

PlannerState: TypeAlias = Literal[
    "idle", "initial_rotation", "path_following", "final_rotation", "arrived"
]
StopMessage: TypeAlias = Literal["arrived", "obstacle_found", "error"]

logger = setup_logger()


class LocalPlanner(Resource):
    cmd_vel: Subject[Twist]
    stopped_navigating: Subject[StopMessage]
    navigation_costmap: Subject[OccupancyGrid]

    _thread: Thread | None = None
    _path: Path | None = None
    _path_clearance: PathClearance | None = None
    _path_distancer: PathDistancer | None = None
    _current_odom: PoseStamped | None = None

    _pose_index: int
    _lock: RLock
    _stop_planning_event: Event
    _state: PlannerState
    _state_unique_id: int
    _global_config: GlobalConfig
    _navigation_map: NavigationMap
    _goal_tolerance: float
    _controller: Controller

    _speed: float = 0.55
    _control_frequency: float = 10
    _orientation_tolerance: float = 0.35
    _navigation_costmap_interval: float = 1.0
    _navigation_costmap_last: float = 0.0

    def __init__(
        self, global_config: GlobalConfig, navigation_map: NavigationMap, goal_tolerance: float
    ) -> None:
        self.cmd_vel = Subject()
        self.stopped_navigating = Subject()
        self.navigation_costmap = Subject()

        self._pose_index = 0
        self._settling_heading: tuple[float, float] | None = None
        self._require_settled_heading = False
        self._lock = RLock()
        self._stop_planning_event = Event()
        self._state = "idle"
        self._state_unique_id = 0
        self._global_config = global_config
        self._navigation_map = navigation_map
        self._goal_tolerance = goal_tolerance
        if self._global_config.planner_robot_speed is not None:
            self._speed = self._global_config.planner_robot_speed

        self._controller = PController(
            self._global_config,
            self._speed,
            self._control_frequency,
            min_linear_velocity=self._global_config.planner_min_linear_velocity,
            min_angular_velocity=self._global_config.planner_min_angular_velocity,
            max_angular_velocity=self._global_config.planner_max_angular_velocity,
        )

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.stop_planning()

    def handle_odom(self, msg: PoseStamped) -> None:
        with self._lock:
            self._current_odom = msg

    def start_planning(
        self, path: Path, known_free_only: bool = False, *, forbidden: Polygon | None = None,
        footprint_radius_m: float | None = None,
    ) -> None:
        self.stop_planning()

        self._stop_planning_event = Event()

        with self._lock:
            self._path = path
            self._require_settled_heading = (
                known_free_only and self._global_config.planner_final_orientation_tolerance is not None
            )
            self._settling_heading = None
            self._path_clearance = PathClearance(
                self._global_config, self._path, known_free_only, forbidden,
                footprint_radius_m=footprint_radius_m,
            )
            self._path_distancer = PathDistancer(self._path)
            self._pose_index = 0
            self._thread = Thread(
                target=self._thread_entrypoint, args=(self._stop_planning_event,), daemon=True
            )
            self._thread.start()

    def stop_planning(self) -> None:
        with self._lock:
            self._stop_planning_event.set()
            self.cmd_vel.on_next(Twist())
            self._thread = None
            self._reset_state()

    def start_direct(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        safe: Callable[[], bool],
        done: Callable[[StopMessage], None],
    ) -> None:
        self.stop_planning()
        with self._lock:
            event = Event()
            self._stop_planning_event = event
            self._change_state("path_following")
            self._thread = Thread(
                target=self._direct_loop, args=(event, start, goal, safe, done), daemon=True
            )
            self._thread.start()

    def _direct_loop(
        self,
        event: Event,
        start: PoseStamped,
        goal: PoseStamped,
        safe: Callable[[], bool],
        done: Callable[[StopMessage], None],
    ) -> None:
        dx = goal.x - start.x
        dy = goal.y - start.y
        length = math.hypot(dx, dy)
        heading = math.atan2(dy, dx) if length > 0.001 else start.orientation.euler[2]
        deadline = time.monotonic() + max(15.0, length / 0.05 + 15.0)
        reason: StopMessage = "error"
        try:
            while not event.is_set() and time.monotonic() < deadline:
                with self._lock:
                    odom = self._current_odom
                if odom is None or not safe():
                    reason = "obstacle_found"
                    break
                x, y = odom.x - start.x, odom.y - start.y
                along = (x * dx + y * dy) / length if length > 0.001 else 0.0
                lateral = abs(x * dy - y * dx) / length if length > 0.001 else math.hypot(x, y)
                if lateral > 0.10 or along > length + 0.05:
                    break
                remaining = length - along
                yaw = odom.orientation.euler[2]
                if length > 0.001 and remaining > 0.04:
                    error = angle_diff(heading, yaw)
                    if abs(error) > 0.15:
                        cmd = self._controller.rotate(error)
                        cmd.linear.x = 0.0
                    else:
                        cmd = Twist(
                            linear=Vector3(min(0.12, max(0.05, remaining * 0.5)), 0, 0),
                            angular=Vector3(0, 0, max(-0.2, min(0.2, error))),
                        )
                else:
                    if math.hypot(odom.x - goal.x, odom.y - goal.y) > 0.06:
                        break
                    error = angle_diff(goal.orientation.euler[2], yaw)
                    if abs(error) < 0.08:
                        reason = "arrived"
                        break
                    cmd = self._controller.rotate(error)
                    cmd.linear.x = 0.0
                with self._lock:
                    if event.is_set():
                        return
                    self.cmd_vel.on_next(cmd)
                event.wait(0.1)
        finally:
            with self._lock:
                active = not event.is_set()
                if active:
                    self.cmd_vel.on_next(Twist())
                    self._change_state("idle")
            if active:
                done(reason)

    def get_state(self) -> NavigationState:
        with self._lock:
            state = self._state

        match state:
            case "idle" | "arrived":
                return NavigationState.IDLE
            case "initial_rotation" | "path_following" | "final_rotation":
                return NavigationState.FOLLOWING_PATH
            case _:
                raise ValueError(f"Unknown planner state: {state}")

    def get_unique_state(self) -> tuple[PlannerState, int]:
        with self._lock:
            return (self._state, self._state_unique_id)

    def _thread_entrypoint(self, event: Event) -> None:
        try:
            self._loop(event)
        except Exception as e:
            traceback.print_exc()
            logger.exception("Error in local planning", exc_info=e)
            self._report_stop(event, "error")
        finally:
            with self._lock:
                if not event.is_set():
                    self._reset_state()
                    self.cmd_vel.on_next(Twist())

    def _report_stop(self, event: Event, reason: StopMessage) -> None:
        with self._lock:
            if not event.is_set():
                self.stopped_navigating.on_next(reason)

    def _change_state(self, new_state: PlannerState) -> None:
        self._state = new_state
        self._state_unique_id += 1
        logger.info("changed state", state=new_state)

    def _loop(self, stop_event: Event) -> None:

        with self._lock:
            path = self._path
            path_clearance = self._path_clearance
            current_odom = self._current_odom

        if path is None or path_clearance is None:
            raise RuntimeError("No path set for local planner.")

        # Determine initial state: skip initial_rotation if already aligned.
        new_state: PlannerState = "initial_rotation"
        if current_odom is not None and len(path.poses) > 0:
            first_yaw = path.poses[0].orientation.euler[2]
            robot_yaw = current_odom.orientation.euler[2]
            initial_yaw_error = angle_diff(first_yaw, robot_yaw)
            logger.info("Initial heading check", error_rad=float(initial_yaw_error),
                        tolerance_rad=self._orientation_tolerance)
            self._controller.reset_yaw_error(initial_yaw_error)
            angle_in_tolerance = abs(initial_yaw_error) < self._orientation_tolerance
            if angle_in_tolerance:
                position_in_tolerance = (
                    path.poses[-1].position.distance(current_odom.position) < 0.01
                )
                if position_in_tolerance:
                    new_state = "final_rotation"
                else:
                    new_state = "path_following"

        with self._lock:
            if stop_event.is_set():
                return
            self._change_state(new_state)

        while not stop_event.is_set():
            start_time = time.perf_counter()

            with self._lock:
                path_clearance.update_costmap(self._navigation_map.binary_costmap)
                path_clearance.update_pose_index(self._pose_index)
                rotating = self._state in ("final_rotation", "arrived")

            self._send_navigation_costmap(path, path_clearance)

            if not rotating and path_clearance.is_obstacle_ahead():
                logger.info("Obstacle detected ahead, stopping local planner.",
                            state=self._state, reason="remaining_path", pose_index=self._pose_index)
                self._report_stop(stop_event, "obstacle_found")
                break

            # Do not let an old worker alter a replacement route after a slow map check.
            with self._lock:
                if stop_event.is_set() or path_clearance is not self._path_clearance:
                    break
                state = self._state
                if rotating and not self._rotation_clear(path_clearance, path):
                    self._report_stop(stop_event, "obstacle_found")
                    break
                if not path_clearance.tracking_clear(self._current_odom):
                    logger.info("Blocked current footprint", state=state)
                    self._report_stop(stop_event, "obstacle_found")
                    break
                if state == "initial_rotation":
                    cmd_vel = self._compute_initial_rotation()
                elif state == "path_following":
                    cmd_vel = self._compute_path_following()
                elif state == "final_rotation":
                    cmd_vel = self._compute_final_rotation()
                elif state == "arrived":
                    self._report_stop(stop_event, "arrived")
                    break
                else:
                    break
                if cmd_vel is None:
                    self._report_stop(stop_event, "obstacle_found")
                    break
                if not stop_event.is_set():
                    self.cmd_vel.on_next(cmd_vel)

            elapsed = time.perf_counter() - start_time
            sleep_time = max(0.0, (1.0 / self._control_frequency) - elapsed)
            stop_event.wait(sleep_time)

        if stop_event.is_set():
            logger.info("Local planner loop exited due to stop event.")

    def _compute_initial_rotation(self) -> Twist | None:
        with self._lock:
            path = self._path
            current_odom = self._current_odom

        assert path is not None
        assert current_odom is not None

        first_pose = path.poses[0]
        first_yaw = first_pose.orientation.euler[2]
        robot_yaw = current_odom.orientation.euler[2]
        yaw_error = angle_diff(first_yaw, robot_yaw)

        if abs(yaw_error) < self._orientation_tolerance:
            with self._lock:
                self._change_state("path_following")
            return self._compute_path_following()

        return self._controller.rotate(yaw_error)

    def get_distance_to_path(self) -> float | None:
        with self._lock:
            path_distancer = self._path_distancer
            current_odom = self._current_odom

        if path_distancer is None or current_odom is None:
            return None

        current_pos = np.array([current_odom.position.x, current_odom.position.y])

        return path_distancer.get_distance_to_path(current_pos)

    def _compute_path_following(self) -> Twist | None:
        with self._lock:
            path_distancer = self._path_distancer
            current_odom = self._current_odom

        assert path_distancer is not None
        assert current_odom is not None

        current_pos = np.array([current_odom.position.x, current_odom.position.y])

        if path_distancer.distance_to_goal(current_pos) < self._goal_tolerance:
            if (self._path_clearance is None or self._path is None
                    or not self._rotation_clear(self._path_clearance, self._path)):
                return None
            logger.info("Reached goal position, starting final rotation")
            with self._lock:
                self._change_state("final_rotation")
            return self._compute_final_rotation()

        closest_index = path_distancer.find_closest_point_index(current_pos)

        with self._lock:
            self._pose_index = closest_index

        lookahead_point = path_distancer.find_lookahead_point(closest_index)
        clearance = self._path_clearance
        if clearance is None or not clearance.tracking_clear(
            current_odom, (float(lookahead_point[0]), float(lookahead_point[1])),
        ):
            return None
        return self._controller.advance(lookahead_point, current_odom)

    def _rotation_clear(self, clearance: PathClearance, path: Path) -> bool:
        odom = self._current_odom
        reason = clearance.final_rotation_blockage(odom, self._goal_tolerance)
        if reason is None:
            return True
        goal = path.poses[-1].position if path.poses else None
        logger.info(
            "Final rotation blocked, stopping local planner.",
            reason=reason, state=self._state,
            position_xy=(odom.position.x, odom.position.y) if odom is not None else None,
            goal_xy=(goal.x, goal.y) if goal is not None else None,
        )
        return False

    def _compute_final_rotation(self) -> Twist:
        with self._lock:
            path = self._path
            current_odom = self._current_odom

        assert path is not None
        assert current_odom is not None

        goal_yaw = path.poses[-1].orientation.euler[2]
        robot_yaw = current_odom.orientation.euler[2]
        yaw_error = angle_diff(goal_yaw, robot_yaw)

        final_tolerance = self._global_config.planner_final_orientation_tolerance
        if final_tolerance is None:
            final_tolerance = self._orientation_tolerance
        if abs(yaw_error) < final_tolerance:
            if self._require_settled_heading:
                # Send zero while the body settles. Never accept repeated reads
                # of the same pose, or one in-tolerance sample during a turn.
                stamp = current_odom.ts
                previous = self._settling_heading
                if (previous is None or stamp < previous[0]
                        or abs(angle_diff(robot_yaw, previous[1])) > math.radians(1.5)):
                    self._settling_heading = (stamp, robot_yaw)
                    return Twist()
                if not 0.12 <= stamp - previous[0] <= 0.5:
                    if stamp - previous[0] > 0.5:
                        self._settling_heading = (stamp, robot_yaw)
                    return Twist()
            logger.info("Final rotation complete, goal reached", yaw_error_rad=float(yaw_error))
            with self._lock:
                self._change_state("arrived")
            return Twist()

        self._settling_heading = None
        cmd = self._controller.rotate(yaw_error)
        cap = self._global_config.planner_final_rotation_speed_cap
        if cap is not None and abs(yaw_error) <= self._orientation_tolerance:
            cmd.angular.z = max(-cap, min(cap, cmd.angular.z))
        return cmd

    def _reset_state(self) -> None:
        with self._lock:
            self._change_state("idle")
            self._path = None
            self._path_clearance = None
            self._path_distancer = None
            self._pose_index = 0
            self._controller.reset_errors()

    def _send_navigation_costmap(self, path: Path, path_clearance: PathClearance) -> None:
        if "DEBUG_NAVIGATION" not in os.environ:
            return

        now = time.time()
        if now - self._navigation_costmap_last < self._navigation_costmap_interval:
            return

        self._navigation_costmap_last = now

        self.navigation_costmap.on_next(self._navigation_map.gradient_costmap)
