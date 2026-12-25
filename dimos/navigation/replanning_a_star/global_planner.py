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

import math
from threading import Event, RLock, Thread, current_thread
import time

import cv2
from dimos_lcm.std_msgs import Bool
import numpy as np
from reactivex import Subject
from reactivex.disposable import CompositeDisposable
from shapely.geometry import Polygon

from dimos.core.global_config import GlobalConfig
from dimos.core.resource import Resource
from dimos.mapping.occupancy.path_resampling import smooth_resample_path
from dimos.msgs.geometry_msgs import Twist
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.geometry_msgs.Vector3 import Vector3
from dimos.msgs.nav_msgs.OccupancyGrid import CostValues, OccupancyGrid
from dimos.msgs.nav_msgs.Path import Path
from dimos.navigation.base import NavigationState
from dimos.navigation.pit_perimeter import safe_path
from dimos.navigation.replanning_a_star.goal_validator import find_safe_goal
from dimos.navigation.replanning_a_star.local_planner import LocalPlanner, StopMessage
from dimos.navigation.replanning_a_star.min_cost_astar import min_cost_astar
from dimos.navigation.replanning_a_star.navigation_map import NavigationMap
from dimos.navigation.replanning_a_star.path_clearance import (
    effective_footprint_radius,
    known_free_blocked,
    known_free_path,
)
from dimos.navigation.replanning_a_star.position_tracker import PositionTracker
from dimos.navigation.replanning_a_star.replan_limiter import ReplanLimiter
from dimos.utils.logging_config import setup_logger
from dimos.utils.trigonometry import angle_diff

logger = setup_logger()


def _should_check_position_stuck(state: str) -> bool:
    """Only XY path following should be judged by XY displacement."""
    return state == "path_following"


def _clear_start_footprint(costmap: OccupancyGrid, robot_pos: Vector3, radius: float) -> None:
    center = costmap.world_to_grid(robot_pos)
    center_x, center_y = int(center.x), int(center.y)
    radius_cells = math.ceil(radius / costmap.resolution)

    for grid_y in range(center_y - radius_cells, center_y + radius_cells + 1):
        for grid_x in range(center_x - radius_cells, center_x + radius_cells + 1):
            if not (0 <= grid_x < costmap.width and 0 <= grid_y < costmap.height):
                continue
            if (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2 > radius_cells**2:
                continue
            costmap.grid[grid_y, grid_x] = CostValues.FREE


class GlobalPlanner(Resource):
    path: Subject[Path]
    goal_reached: Subject[Bool]

    _current_odom: PoseStamped | None = None
    _current_goal: PoseStamped | None = None
    _goal_reached: bool = False
    _thread: Thread | None = None

    _global_config: GlobalConfig
    _navigation_map: NavigationMap
    _local_planner: LocalPlanner
    _position_tracker: PositionTracker
    _replan_limiter: ReplanLimiter
    _disposables: CompositeDisposable
    _stop_planner: Event
    _replan_event: Event
    _replan_reason: tuple[PoseStamped, StopMessage] | None
    _lock: RLock

    _safe_goal_tolerance: float = 4.0
    _goal_tolerance: float = 0.2
    _rotation_tolerance: float = math.radians(15)
    _max_replan_attempts: int = 10
    _stuck_time_window: float = 8.0
    _max_path_deviation: float = 0.9

    def __init__(self, global_config: GlobalConfig) -> None:
        self.path = Subject()
        self.goal_reached = Subject()

        self._global_config = global_config
        self._navigation_map = NavigationMap(self._global_config)
        self._forbidden_polygon: Polygon | None = None
        self._footprint_radius_m = global_config.robot_rotation_diameter / 2
        self._stop_on_blocked = False
        self._blocked_reason = ""
        self._local_planner = LocalPlanner(
            self._global_config, self._navigation_map, self._goal_tolerance
        )
        self._position_tracker = PositionTracker(self._stuck_time_window)
        self._replan_limiter = ReplanLimiter()
        self._disposables = CompositeDisposable()
        self._stop_planner = Event()
        self._replan_event = Event()
        self._replan_reason = None
        self._lock = RLock()
        self._command_lock = RLock()
        self._direct = False
        self._known_free_only = False
        self._direct_status = "idle"
        self._direct_token: object | None = None
        self._direct_result: tuple[object, StopMessage] | None = None
        self._odom_received = 0.0
        self._map_received = 0.0

    def start(self) -> None:
        self._local_planner.start()
        self._disposables.add(
            self._local_planner.stopped_navigating.subscribe(self._on_stopped_navigating)
        )
        self._stop_planner.clear()
        self._thread = Thread(target=self._thread_entrypoint, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.cancel_goal()
        self._local_planner.stop()
        self._disposables.dispose()
        self._stop_planner.set()
        self._replan_event.set()

        if self._thread is not None and self._thread is not current_thread():
            self._thread.join(2)
            if self._thread.is_alive():
                logger.error("GlobalPlanner thread did not stop in time.")
            self._thread = None

    def handle_odom(self, msg: PoseStamped) -> None:
        with self._lock:
            self._current_odom = msg
            self._odom_received = time.monotonic()

        self._local_planner.handle_odom(msg)
        self._position_tracker.add_position(msg)

    def handle_global_costmap(self, msg: OccupancyGrid) -> None:
        with self._lock:
            self._navigation_map.update(msg)
            self._map_received = time.monotonic()

    def handle_goal_request(
        self, goal: PoseStamped, known_free_only: bool = False,
        forbidden_boundary=None, footprint_radius_m: float | None = None,
        stop_on_blocked: bool = False,
    ) -> bool:
        with self._command_lock:
            return self._handle_goal_request(
                goal, known_free_only, forbidden_boundary, footprint_radius_m, stop_on_blocked
            )

    def _handle_goal_request(
        self, goal: PoseStamped, known_free_only: bool = False,
        forbidden_boundary=None, footprint_radius_m: float | None = None,
        stop_on_blocked: bool = False,
    ) -> bool:
        if footprint_radius_m is not None and not known_free_only:
            raise ValueError("surveyed footprint requires a known-free route")
        radius = effective_footprint_radius(self._global_config, footprint_radius_m)
        forbidden = None
        if forbidden_boundary is not None:
            forbidden = Polygon(forbidden_boundary)
            if not known_free_only or not forbidden.is_valid or forbidden.is_empty or forbidden.area <= 0:
                raise ValueError("invalid forbidden region")
        logger.info("Got new goal", goal=str(goal))
        # Quiesce the old controller before publishing a replacement goal.
        self._local_planner.stop_planning()
        with self._lock:
            self._replan_reason = None
            self._current_goal = goal
            self._stop_on_blocked = stop_on_blocked
            self._blocked_reason = ""
            self._known_free_only = known_free_only
            self._forbidden_polygon = forbidden
            self._footprint_radius_m = radius
            self._direct = False
            self._direct_token = None
            self._direct_result = None
            self._goal_reached = False
        self._replan_limiter.reset()
        accepted = self._plan_path()
        if not accepted:
            self.cancel_goal()
        return accepted

    def handle_direct_goal(self, goal: PoseStamped) -> bool:
        with self._command_lock:
            return self._handle_direct_goal(goal)

    def _handle_direct_goal(self, goal: PoseStamped) -> bool:
        with self._lock:
            if self._current_goal is not None:
                return False
            self._direct_status = "error"
            self._replan_reason = None
            self._replan_event.clear()
            start = self._current_odom
            if start is None or abs(time.time() - goal.ts) > 3 or not self._direct_safe(goal):
                return False
            dx, dy = goal.x - start.x, goal.y - start.y
            distance = math.hypot(dx, dy)
            rotation = abs(angle_diff(goal.yaw, start.yaw))
            if (
                0.001 < distance < 0.10 - 1e-9
                or distance > 2.0 + 1e-9
                or (distance <= 0.001 and not math.radians(10) <= rotation < math.pi - 0.01)
            ):
                return False
            if distance > 0.001 and (
                abs(angle_diff(math.atan2(dy, dx), start.yaw)) > 0.15
                or abs(angle_diff(goal.yaw, start.yaw)) > 0.08
            ):
                return False
            self._current_goal = goal
            self._goal_reached = False
            self._direct = True
            self._stop_on_blocked = False
            self._blocked_reason = ""
            self._direct_status = "running"
            token = object()
            self._direct_token = token
        self._local_planner.start_direct(
            start,
            goal,
            lambda: self._direct_safe(goal),
            lambda reason: self._on_direct_finished(token, reason),
        )
        return True

    def _on_direct_finished(self, token: object, reason: StopMessage) -> None:
        with self._lock:
            if self._direct_token is not token:
                return
            self._direct_result = (token, reason)
        self._replan_event.set()

    def get_direct_goal_result(self) -> str:
        with self._lock:
            return self._direct_status

    def _direct_safe(self, goal: PoseStamped) -> bool:
        with self._lock:
            odom = self._current_odom
            try:
                grid = self._navigation_map.binary_costmap
            except ValueError:
                return False
            now, wall = time.monotonic(), time.time()
            if odom is None or now - self._odom_received > 2 or now - self._map_received > 3:
                return False
            values = (
                odom.x,
                odom.y,
                odom.yaw,
                odom.ts,
                goal.x,
                goal.y,
                goal.yaw,
                goal.ts,
                grid.ts,
                grid.resolution,
                grid.origin.position.x,
                grid.origin.position.y,
                grid.origin.orientation.euler[2],
            )
            if not all(math.isfinite(v) for v in values) or grid.resolution <= 0:
                return False
            if any(abs(wall - stamp) > 3 for stamp in (odom.ts, grid.ts)):
                return False
            if (
                not odom.frame_id
                or odom.frame_id != goal.frame_id
                or grid.frame_id != goal.frame_id
            ):
                return False
            if abs(grid.origin.orientation.euler[2]) > 1e-6:
                return False
            a, b = grid.world_to_grid(odom.position), grid.world_to_grid(goal.position)
            radius = (
                math.ceil(self._global_config.robot_rotation_diameter / (2 * grid.resolution)) + 1
            )
            points = [(round(a.x), round(a.y)), (round(b.x), round(b.y))]
            if any(
                x - radius < 0
                or y - radius < 0
                or x + radius >= grid.width
                or y + radius >= grid.height
                for x, y in points
            ):
                return False
            margin = radius + 1
            x0 = max(0, min(x for x, _ in points) - margin)
            y0 = max(0, min(y for _, y in points) - margin)
            x1 = min(grid.width, max(x for x, _ in points) + margin + 1)
            y1 = min(grid.height, max(y for _, y in points) + margin + 1)
            region = grid.grid[y0:y1, x0:x1]
            mask = np.zeros(region.shape, dtype=np.uint8)
            local = [(x - x0, y - y0) for x, y in points]
            cv2.line(mask, local[0], local[1], 1, radius * 2 + 1)
            cv2.circle(mask, local[0], radius, 1, -1)
            cv2.circle(mask, local[1], radius, 1, -1)
            return bool(np.all(region[mask != 0] == CostValues.FREE))

    def cancel_goal(
        self,
        *,
        but_will_try_again: bool = False,
        arrived: bool = False,
        expected_direct: object | None = None,
        direct_outcome: StopMessage | None = None,
    ) -> None:
        with self._command_lock:
            self._cancel_goal(
                but_will_try_again=but_will_try_again,
                arrived=arrived,
                expected_direct=expected_direct,
                direct_outcome=direct_outcome,
            )

    def _arrival_error(self) -> str:
        """Called under _lock for the original continuous goal, including monitor arrivals."""
        odom, goal = self._current_odom, self._current_goal
        now = time.monotonic()
        if odom is None or goal is None or not odom.frame_id or odom.frame_id != goal.frame_id:
            return "frame_mismatch"
        if not 0 <= now - self._odom_received <= 0.75:
            return "odom_stale"
        if not 0 <= now - self._map_received <= 3.0:
            return "map_stale"
        try:
            grid = self._navigation_map.binary_costmap
            if grid.frame_id != odom.frame_id:
                return "frame_mismatch"
            points = [(p.position.x, p.position.y) for p in (odom, goal)]
            if not math.dist(*points) <= self._goal_tolerance:
                return "distance"
            tolerance = self._global_config.planner_final_orientation_tolerance
            if tolerance is None:
                tolerance = self._rotation_tolerance
            if not abs(angle_diff(goal.orientation.euler[2], odom.orientation.euler[2])) < tolerance:
                return "yaw"
            if not known_free_path(
                grid, Path(frame_id=odom.frame_id, poses=[odom, goal]), self._footprint_radius_m
            ):
                return "footprint_not_free"
            if self._forbidden_polygon is not None and not safe_path(self._forbidden_polygon, points):
                return "forbidden_boundary"
            return ""
        except (ValueError, TypeError, ArithmeticError):
            return "invalid_geometry"

    def _recheck_stopped_arrival(self, goal: PoseStamped) -> None:
        """Wait briefly for sensor updates after local stop. Never retry motion or blocked space."""
        for attempt in range(5):
            with self._lock:
                if (self._current_goal is not goal or self._direct or not self._known_free_only
                        or self._blocked_reason or self._stop_planner.is_set()):
                    return
                reason = self._arrival_error()
                if reason not in ("distance", "odom_stale", "map_stale", "yaw"):
                    if reason:
                        # Do not lose a hard rejection if another map arrives before cancellation.
                        self._blocked_reason = "arrival_" + reason
                    return
                if not attempt:
                    logger.info("Rechecking stopped arrival", reason=reason)
            # Leave both locks available for cancellation, goal changes and sensor callbacks.
            if self._stop_planner.wait(0.06):
                return

    def _cancel_goal(
        self,
        *,
        but_will_try_again: bool,
        arrived: bool,
        expected_direct: object | None,
        direct_outcome: StopMessage | None,
    ) -> None:
        logger.info("Cancelling goal.", but_will_try_again=but_will_try_again, arrived=arrived)

        with self._lock:
            if expected_direct is not None and self._direct_token is not expected_direct:
                return
            rejected = self._known_free_only and self._blocked_reason.startswith("arrival_")
            if self._stop_on_blocked and self._blocked_reason and not rejected:
                arrived = False
            if arrived and self._known_free_only:
                error = (self._blocked_reason.removeprefix("arrival_") if rejected
                         else self._arrival_error())
                odom, goal = self._current_odom, self._current_goal
                now = time.monotonic()
                distance = None
                if odom is not None and goal is not None:
                    distance = math.hypot(odom.x - goal.x, odom.y - goal.y)
                yaw_error = (angle_diff(goal.orientation.euler[2], odom.orientation.euler[2])
                             if goal is not None and odom is not None else None)
                logger.info("Known-free arrival check", reason=error or "confirmed",
                            yaw_error_rad=yaw_error,
                            distance_m=distance, tolerance_m=self._goal_tolerance,
                            odom_age_s=now - self._odom_received, map_age_s=now - self._map_received)
                if error:
                    self._blocked_reason = "arrival_" + error
                    arrived = False
            was_direct = self._direct
            self._position_tracker.reset_data()

            if not but_will_try_again:
                self._current_goal = None
                self._direct = False
                self._direct_token = None
                self._direct_result = None
                self._goal_reached = arrived
                self._replan_limiter.reset()

        self.path.on_next(Path())
        self._local_planner.stop_planning()
        if not but_will_try_again:
            with self._lock:
                self._known_free_only = False

        if was_direct and not but_will_try_again:
            with self._lock:
                self._direct_status = direct_outcome or "idle"

        if not but_will_try_again:
            self.goal_reached.on_next(Bool(arrived))

    def get_state(self) -> NavigationState:
        state = self._local_planner.get_state()
        with self._lock:
            # A global goal can still be active while the local controller is idle.
            if state is NavigationState.IDLE and self._current_goal is not None and not self._direct:
                return NavigationState.PLANNING
        return state

    def get_blocked_reason(self) -> str:
        """Survive cancellation at a segment boundary, reset only on a new goal."""
        with self._lock:
            return self._blocked_reason

    def is_goal_reached(self) -> bool:
        with self._lock:
            return self._goal_reached

    @property
    def cmd_vel(self) -> Subject[Twist]:
        return self._local_planner.cmd_vel

    @property
    def navigation_costmap(self) -> Subject[OccupancyGrid]:
        return self._local_planner.navigation_costmap

    def _thread_entrypoint(self) -> None:
        """Monitor if the robot is stuck, veers off track, or stopped navigating."""

        last_id = -1
        last_stuck_check = time.perf_counter()

        while not self._stop_planner.is_set():
            # Wait for either timeout or replan signal from local planner.
            replanning_wanted = self._replan_event.wait(timeout=0.1)

            if self._stop_planner.is_set():
                break

            # Handle stop message from local planner (priority)
            if replanning_wanted:
                self._replan_event.clear()
                with self._lock:
                    reason = self._replan_reason
                    result = self._direct_result
                    self._direct_result = None
                    self._replan_reason = None
                if result is not None:
                    self.cancel_goal(
                        arrived=result[1] == "arrived",
                        expected_direct=result[0],
                        direct_outcome=result[1],
                    )
                    last_stuck_check = time.perf_counter()
                    continue

                if reason is not None:
                    if reason[1] == "arrived":
                        self._recheck_stopped_arrival(reason[0])
                    self._handle_stop_message(reason[1], expected_goal=reason[0])
                    last_stuck_check = time.perf_counter()
                    continue

            with self._lock:
                current_goal = self._current_goal
                current_odom = self._current_odom
                direct = self._direct
                strict_heading = self._known_free_only and (
                    self._global_config.planner_final_orientation_tolerance is not None
                )

            if direct:
                continue
            if not current_goal or not current_odom:
                continue

            final_tolerance = self._global_config.planner_final_orientation_tolerance
            if final_tolerance is None:
                final_tolerance = self._rotation_tolerance
            # A single monitor sample must not race the local zero-speed heading check.
            if (
                not strict_heading and math.hypot(
                    current_goal.position.x - current_odom.position.x,
                    current_goal.position.y - current_odom.position.y,
                ) < self._goal_tolerance
                and abs(
                    angle_diff(current_goal.orientation.euler[2], current_odom.orientation.euler[2])
                )
                < final_tolerance
            ):
                logger.info("Close enough to goal. Accepting as arrived.")
                with self._command_lock:
                    with self._lock:
                        still_current = not self._direct and self._current_goal is current_goal
                    if still_current:
                        self.cancel_goal(arrived=True)
                continue

            # Check if robot has veered too far off the path
            deviation = self._local_planner.get_distance_to_path()
            if deviation is not None and deviation > self._max_path_deviation:
                logger.info(
                    "Robot veered off track.",
                    deviation=round(deviation, 2),
                    threshold=self._max_path_deviation,
                )
                self._replan_path(expected_goal=current_goal)
                last_stuck_check = time.perf_counter()
                continue

            state, new_id = self._local_planner.get_unique_state()

            if new_id != last_id:
                last_id = new_id
                last_stuck_check = time.perf_counter()
                continue

            if (
                _should_check_position_stuck(state)
                and time.perf_counter() - last_stuck_check > self._stuck_time_window
                and self._position_tracker.is_stuck()
            ):
                logger.info("Robot is stuck.")
                self._replan_path(expected_goal=current_goal)
                last_stuck_check = time.perf_counter()

    def _on_stopped_navigating(self, stop_message: StopMessage) -> None:
        with self._lock:
            goal = self._current_goal
            if goal is None or self._direct:
                return
            if self._stop_on_blocked:
                if self._blocked_reason:
                    return
                if stop_message != "arrived":
                    self._blocked_reason = str(stop_message)
            self._replan_reason = goal, stop_message
        # Signal the monitoring thread to do the replanning. This is so we don't have two
        # threads which could be replanning at the same time.
        self._replan_event.set()

    def _handle_stop_message(
        self, stop_message: StopMessage, *, expected_goal: PoseStamped | None = None,
    ) -> None:
        with self._command_lock:
            with self._lock:
                if self._direct or (
                    expected_goal is not None and self._current_goal is not expected_goal
                ):
                    return
            self._handle_normal_stop_message(stop_message)

    def _handle_normal_stop_message(self, stop_message: StopMessage) -> None:
        self.path.on_next(Path())

        if stop_message == "arrived":
            logger.info("Local arrival received, checking final pose.")
            self.cancel_goal(arrived=True)
        elif stop_message == "obstacle_found":
            logger.info("Local planner detected an obstacle.")
            self._replan_path()
        elif stop_message == "error":
            logger.info("Failure in navigation.")
            self._replan_path()
        else:
            logger.error(f"No code to handle '{stop_message}'.")
            self.cancel_goal()

    def _replan_path(self, *, expected_goal: PoseStamped | None = None) -> None:
        with self._command_lock:
            with self._lock:
                if self._direct or (
                    expected_goal is not None and self._current_goal is not expected_goal
                ):
                    return
                stop = self._stop_on_blocked and self._current_goal is not None
                if stop and not self._blocked_reason:
                    self._blocked_reason = "stuck_or_deviation"
            if stop:
                logger.info("Stopping instead of replanning as requested.")
                self.cancel_goal()
                return
            self._replan_normal_path()

    def _replan_normal_path(self) -> None:
        with self._lock:
            current_odom = self._current_odom
            current_goal = self._current_goal

        logger.info("Replanning.", attempt=self._replan_limiter.get_attempt())

        if current_odom is None or current_goal is None:
            logger.warning(
                "Skipping replan due to missing planner state.",
                has_odom=current_odom is not None,
                has_goal=current_goal is not None,
            )
            return

        final_tolerance = self._global_config.planner_final_orientation_tolerance
        yaw_aligned = final_tolerance is None or abs(
            angle_diff(current_goal.orientation.euler[2], current_odom.orientation.euler[2])
        ) < final_tolerance
        if (
            math.hypot(
                current_goal.position.x - current_odom.position.x,
                current_goal.position.y - current_odom.position.y,
            ) < self._goal_tolerance
            and yaw_aligned
        ):
            self.cancel_goal(arrived=True)
            return

        if not self._replan_limiter.can_retry(current_odom.position):
            self.cancel_goal()
            return

        self._replan_limiter.will_retry()

        if not self._plan_path():
            self.cancel_goal()

    def _plan_path(self) -> bool:
        self.cancel_goal(but_will_try_again=True)

        with self._lock:
            current_odom = self._current_odom
            current_goal = self._current_goal

        if current_goal is None:
            logger.warning(
                "Ignoring plan request because goal was cleared before planning started."
            )
            return False

        if current_odom is None:
            logger.warning("Cannot handle goal request: missing odometry.")
            return False

        if self._known_free_only:
            with self._lock:
                try:
                    grid = self._navigation_map.binary_costmap
                except ValueError:
                    return False
                now = time.monotonic()
                if not (
                    current_odom.frame_id and current_odom.frame_id == grid.frame_id
                    and current_goal.frame_id == grid.frame_id
                    and 0 <= now - self._odom_received <= 0.75
                    and 0 <= now - self._map_received <= 3.0
                ):
                    logger.warning("Cannot plan known-free route with stale or mismatched inputs.")
                    return False

        try:
            safe_goal = self._find_safe_goal(current_goal.position)
        except ValueError:
            logger.warning("Cannot plan a route without a valid costmap.")
            return False

        if not safe_goal:
            return False

        path = self._find_wide_path(safe_goal, current_odom.position)

        if not path:
            logger.warning(
                "No path found to the goal.", x=round(safe_goal.x, 3), y=round(safe_goal.y, 3)
            )
            return False

        if self._known_free_only:
            # A* emits a grid coordinate. Keep the actual observation position
            # through smoothing and validate the entire corrected approach below.
            if not path.poses or path.frame_id != current_goal.frame_id:
                return False
            path = Path(frame_id=path.frame_id, poses=[*path.poses[:-1], current_goal])
        resampled_path = smooth_resample_path(path, current_goal, 0.1)
        if (
            self._global_config.planner_final_orientation_tolerance is not None
            and resampled_path.poses
        ):
            resampled_path.poses[-1].orientation = current_goal.orientation

        if self._known_free_only:
            if not resampled_path.poses or resampled_path.frame_id != current_goal.frame_id:
                return False
            resampled_path.poses[-1] = current_goal
            # The grid route can start at a cell centre. Include the physical approach
            # without changing the route or initial orientation given to the controller.
            if resampled_path.frame_id != current_odom.frame_id:
                return False
            approach = Path(
                frame_id=resampled_path.frame_id, poses=[current_odom, *resampled_path.poses]
            )
            if not known_free_path(
                self._navigation_map.binary_costmap, approach, self._footprint_radius_m,
            ):
                logger.warning("Approach or smoothed path leaves known free space.")
                return False

        if self._forbidden_polygon is not None and not safe_path(
            self._forbidden_polygon,
            [(current_odom.position.x, current_odom.position.y)]
            + [(p.position.x, p.position.y) for p in resampled_path.poses],
        ):
            logger.warning("Smoothed path intersects the forbidden region.")
            return False

        self.path.on_next(resampled_path)

        if self._known_free_only:
            self._local_planner.start_planning(
                resampled_path, known_free_only=True, forbidden=self._forbidden_polygon,
                footprint_radius_m=self._footprint_radius_m,
            )
        else:
            self._local_planner.start_planning(resampled_path)
        return True

    def _find_wide_path(self, goal: Vector3, robot_pos: Vector3) -> Path | None:
        prefer_wide = not self._known_free_only and self._global_config.planner_prefer_wide_paths
        sizes_to_try = (1.6, 1.1) if prefer_wide else (1.1,)

        for size in sizes_to_try:
            costmap = self._navigation_map.make_gradient_costmap(size)
            if self._known_free_only:
                binary = self._navigation_map.binary_costmap
                blocked = known_free_blocked(binary, self._footprint_radius_m)
                costmap.grid[blocked != 0] = CostValues.OCCUPIED
                if self._forbidden_polygon is not None:
                    coords = []
                    for x, y in self._forbidden_polygon.exterior.coords:
                        cell = binary.world_to_grid(Vector3(x, y, 0))
                        if not all(math.isfinite(v) and abs(v) < 1000000 for v in (cell.x, cell.y)):
                            return None
                        coords.append([round(cell.x), round(cell.y)])
                    mask = np.zeros(costmap.grid.shape, dtype=np.uint8)
                    cv2.fillPoly(mask, [np.asarray(coords, dtype=np.int32)], 1)
                    mask = cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8))
                    costmap.grid[mask != 0] = CostValues.OCCUPIED
                start = binary.world_to_grid(robot_pos)
                x, y = int(start.x), int(start.y)
                if not (0 <= x < binary.width and 0 <= y < binary.height) or costmap.grid[y, x] >= CostValues.OCCUPIED:
                    return None
            else:
                _clear_start_footprint(
                    costmap, robot_pos, radius=self._global_config.robot_rotation_diameter / 2,
                )
            path = min_cost_astar(costmap, goal, robot_pos)
            if path and path.poses:
                logger.info(f"Found path {size}x robot width.")
                return path

        return None

    def _find_safe_goal(self, goal: Vector3) -> Vector3 | None:
        costmap = self._navigation_map.binary_costmap

        if self._known_free_only:
            return goal if costmap.cell_value(goal) == CostValues.FREE else None
        if costmap.cell_value(goal) == CostValues.UNKNOWN:
            return goal

        safe_goal = find_safe_goal(
            costmap,
            goal,
            algorithm="bfs_contiguous",
            cost_threshold=CostValues.OCCUPIED,
            min_clearance=self._global_config.robot_rotation_diameter / 2,
            # A substituted free cell is not the requested observation point.
            # Keep the map-correction radius inside the arrival acceptance radius
            # so the planner cannot report success at a materially different pose.
            max_search_distance=min(self._safe_goal_tolerance, self._goal_tolerance),
        )

        if safe_goal is None:
            logger.warning("No safe goal found near requested target.")
            return None

        goals_distance = safe_goal.distance(goal)
        if goals_distance > 0.2:
            logger.warning(f"Travelling to goal {goals_distance}m away from requested goal.")

        logger.info("Found safe goal.", x=round(safe_goal.x, 2), y=round(safe_goal.y, 2))

        return safe_goal
